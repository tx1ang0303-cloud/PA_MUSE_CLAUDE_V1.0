"""Offline checks of poll-to-market fill identity and handoff after a process restart."""
import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import range_order_intent as intent


INST = "SOL-USDT-SWAP"
OID = "20700001"


@pytest.fixture
def market_book(tmp_path, monkeypatch):
    db = tmp_path / "market-intents.sqlite3"
    client = intent.prepare(db, prefix="mk")
    assert intent.begin_send(db, client)
    st = {"symbol": "SOL", "inst": INST, "side": "long", "tier": "确认", "system": "crypto",
          "market_client_id": client, "market_send_db": str(db), "entry": 100, "stop": 99,
          "tp1": 102, "tp2": 103, "margin": 25, "risk": 1, "created": 1, "expires": 999999}
    # A fresh JSON object deliberately excludes all in-process state from the first send.
    r = SimpleNamespace(st=json.loads(json.dumps(st)), db=db, client=client, pos=[], fills=[], order=None,
                        owned=[], mixed=[], plan=[], queries=[], logs=[])
    def fake_query(*args):
        r.queries.append(args)
        if args[:2] == ("swap", "get"):
            return [r.order] if r.order else []
        if args[:2] == ("swap", "fills"):
            return r.fills
        if args[:2] == ("account", "positions-history"):
            return []
        pytest.fail(f"unexpected venue command {args}")
    monkeypatch.setattr(cycle, "okx_json", fake_query)
    monkeypatch.setattr(cycle, "positions", lambda inst: r.pos)
    monkeypatch.setattr(cycle, "_mark_owned", lambda *a, **kw: r.owned.append((a, kw)) or True)
    monkeypatch.setattr(cycle, "_mark_mixed", lambda *a, **kw: r.mixed.append((a, kw)) or True)
    monkeypatch.setattr(cycle, "_record_rule_market_fill", lambda *a, **kw: r.plan.append((a, kw)) or True)
    monkeypatch.setattr(cycle, "log", r.logs.append)
    monkeypatch.setattr(cycle, "run", lambda *a, **kw: pytest.fail("recovery tried to send a new order"))
    return r


def sample_order(r, state="filled", qty=2):
    r.order = {"instId": INST, "ordId": OID, "clOrdId": r.client, "side": "buy",
               "posSide": "long", "ordType": "market", "state": state, "accFillSz": str(qty),
               "cTime": "10000", "fillTime": "10010" if qty else "", "avgPx": "100", "reduceOnly": "false"}
    r.fills = [{"instId": INST, "ordId": OID, "posSide": "long", "side": "buy", "tradeId": "90",
                "fillTime": "10010", "ts": "10010", "fillSz": str(qty), "fillPx": "100"}] if qty else []
    r.pos = [{"posSide": "long", "pos": qty, "avgPx": 100, "cTime": 10010}] if qty else []


@pytest.mark.parametrize("receipt_saved", [True, False])
def test_restart_acceptance_does_not_prove_position(market_book, receipt_saved):
    r = market_book
    if receipt_saved:
        intent.settle(r.db, r.client, OID)
    sample_order(r, "live", 0)
    r.pos = [{"posSide": "long", "pos": 2, "avgPx": 100, "cTime": 10010}]
    assert not cycle._reconcile_rule_market(INST, r.st)
    assert not r.owned and not r.plan
    assert not intent.begin_send(r.db, r.client)


def test_uncertain_send_unrelated_same_side_position_does_not_become_system(market_book):
    r = market_book
    r.pos = [{"posSide": "long", "pos": 2, "avgPx": 100, "cTime": 10010}]
    assert not cycle._reconcile_rule_market(INST, r.st)
    assert not cycle._reconcile_rule_market(INST, json.loads(json.dumps(r.st)))
    assert not r.owned and not r.plan and not intent.begin_send(r.db, r.client)


def test_receipt_id_cannot_be_replaced_by_response_for_another_order(market_book):
    r = market_book
    intent.settle(r.db, r.client, OID)
    sample_order(r)
    r.order["ordId"] = "9876543"
    assert not cycle._reconcile_rule_market(INST, r.st)
    assert not r.owned and not r.plan


def test_confirmed_order_does_not_claim_position_if_account_fill_window_is_truncated(market_book):
    r = market_book
    sample_order(r)
    r.fills.extend({"instId": INST, "ordId": "other-side", "posSide": "short", "side": "sell",
                    "tradeId": str(1000+i), "fillTime": str(10500+i), "fillSz": "1"}
                   for i in range(99))
    assert not cycle._reconcile_rule_market(INST, r.st)
    assert not r.owned and not r.plan


@pytest.mark.parametrize("mismatch", ["client", "inst", "side", "pos_side", "type", "fills", "positions"])
def test_wrong_or_incomplete_evidence_never_claims(market_book, mismatch):
    r = market_book
    sample_order(r)
    field = {"client": ("clOrdId", "wrong"), "inst": ("instId", "ETH-USDT-SWAP"),
             "side": ("side", "sell"), "pos_side": ("posSide", "short"), "type": ("ordType", "limit")}
    if mismatch in field:
        key, val = field[mismatch]
        r.order[key] = val
    elif mismatch == "fills":
        r.fills[0]["ordId"] = "unrelated"
    else:
        r.pos = None
    assert not cycle._reconcile_rule_market(INST, r.st)
    assert not r.owned and not r.plan


def test_old_manual_position_is_never_claimed(market_book):
    r = market_book
    sample_order(r)
    r.pos[0]["cTime"] = 9000
    cycle._reconcile_rule_market(INST, r.st)
    assert not r.owned and not r.plan


def test_actual_fill_after_restart_matches_fresh_reduced_position(market_book):
    r = market_book
    sample_order(r)
    r.pos[0]["pos"] = 1
    r.fills += [{"instId": INST, "ordId": "reduce", "side": "sell", "posSide": "long",
                 "tradeId": "91", "fillSz": "1", "fillTime": "10012", "ts": "10012", "fillPx": "101"}]
    assert cycle._reconcile_rule_market(INST, r.st)
    assert len(r.owned) == 1 and not r.mixed


def test_manual_addition_is_not_owned_even_if_qty_does_not_exceed_original_fill(market_book):
    r = market_book
    sample_order(r)
    r.fills += [{"instId": INST, "ordId": "reduce", "side": "sell", "posSide": "long", "tradeId": "91",
                 "fillSz": "1", "fillTime": "10012", "ts": "10012", "fillPx": "101"},
                {"instId": INST, "ordId": "manual", "side": "buy", "posSide": "long", "tradeId": "92",
                 "fillSz": "1", "fillTime": "10014", "ts": "10014", "fillPx": "100"}]
    cycle._reconcile_rule_market(INST, r.st)
    assert not r.owned and not r.plan


def test_canceled_zero_fill_releases_without_linking_manual_exposure(market_book):
    r = market_book
    sample_order(r, "canceled", 0)
    r.pos = [{"pos": 3, "posSide": "long", "cTime": 10001, "avgPx": 100}]
    assert cycle._reconcile_rule_market(INST, r.st)
    assert not r.plan and not r.owned and not r.mixed


def test_market_pending_survives_wait_replacement_breaker_and_retirement(market_book, monkeypatch):
    r = market_book
    cycle._save_pending({INST: r.st})
    monkeypatch.setattr(cycle, "MANUAL_BUSY", set())
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda *a: pytest.fail("unknown market jumped back to polling"))
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda *a: pytest.fail("unknown market replaced with new order"))
    cycle.register_rule_setups([{"symbol": "SOL", "system": "crypto", "outcome": "wait"}], now=12)
    cycle.register_rule_setups([{"symbol": "SOL", "outcome": "trade", "system": "crypto", "setup": "H1",
                                 "plan": {"order_direction": "做多", "tier": "确认", "entry_price": 101,
                                          "stop_loss_price": 100, "take_profit_price": 104}}], now=13)
    cycle.process_rule_triggers(now=14)
    cycle.cancel_resting_entries("breaker")
    monkeypatch.setattr(cycle, "_entry_block_reason", lambda *a: "退役")
    cycle._retire_ineligible_pending()
    assert cycle._load_pending()[INST]["market_client_id"] == r.client
    assert cycle._trigger_reserved_margin() == 25
    assert cycle._open_risk_usdt([]) >= 1
    assert cycle._range_foreign(INST, {"orders": {}, "filled": {}}, {}, [])[1]
    assert INST in cycle._system_active_insts("crypto")
    assert not intent.begin_send(r.db, r.client)
    # The stand-alone guard process reads the same snapshot before using its price-matching fallback.
    spec = importlib.util.spec_from_file_location("market_owner_probe", Path(cycle.__file__).with_name("trade_guard.py"))
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    monkeypatch.setattr(guard, "BASE", cycle.RULES_PENDING_FILE.parent)
    monkeypatch.setattr(guard, "STATE_FILE", cycle.RULES_PENDING_FILE.with_suffix(".state.json"))
    assert guard.position_owner(INST, {"posSide": "long", "pos": 2, "cTime": 10010, "avgPx": 100}) == "unknown"


def test_unknown_market_and_trigger_reserve_two_distinct_instruments(market_book):
    r = market_book
    cycle._save_pending({INST: r.st, "ETH-USDT-SWAP": {"symbol": "ETH", "side": "short", "tier": "确认",
                                                       "trigger_client_id": "tg-other",
                                                       "margin": 40, "risk": 2, "system": "crypto"}})
    assert cycle._trigger_reserved_margin() == 65
    assert cycle._open_risk_usdt([]) == 3
    assert {INST, "ETH-USDT-SWAP"} <= cycle._system_active_insts("crypto")
