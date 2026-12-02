import json

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge
import range_order_intent as intent
from rule_trigger_receipt import placement


INST = "SOL-USDT-SWAP"
TRADE = {"symbol": "SOL", "outcome": "trade", "setup": "H2", "system": "crypto",
         "plan": {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 69,
                  "take_profit_price": 73, "tier": "确认"}}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", tmp_path / "pending.json")
    monkeypatch.setattr(cycle, "RANGE_STATE_FILE", tmp_path / "range.json")
    monkeypatch.setattr(cycle, "MANUAL_BUSY", set())
    monkeypatch.setattr(cycle, "RULES_USE_TRIGGER_ORDERS", True)
    monkeypatch.setattr(cycle, "log", lambda msg: None)
    monkeypatch.setattr(cycle, "okx_json", lambda *args: None)
    monkeypatch.setattr(cycle, "_trigger_algo_detail", lambda *args, **kw: None)
    monkeypatch.setattr(cycle, "execute_rule_setup", lambda *args: pytest.fail("uncertain submission reached polling"))
    return cycle._trigger_intent_db()


def test_bridge_uses_exchange_alias_and_accepts_only_correlated_reply(isolated, monkeypatch):
    cid = intent.prepare(isolated, prefix="tg")
    detail = dict(trigger_client_id=cid, trigger_intent_db=isolated, side="buy", posSide="long",
                  sz=1, entry_price=70.5, stop_loss_price=69)
    saved, sends = [], []
    monkeypatch.setattr(bridge, "record_plan", lambda d: saved.append(d["trigger_client_id"]))

    def place(cmd):
        assert saved == [cid]
        sends.append(cmd)
        assert cmd[cmd.index("--clOrdId") + 1] == cid
        assert "--algoClOrdId" not in cmd
        return json.dumps([{"algoId": "123", "algoClOrdId": cid, "sCode": "0"}])

    assert bridge.place_trigger_entry(INST, detail, place) == "123"
    assert bridge.place_trigger_entry(INST, detail, place) is None
    assert len(sends) == 1
    assert intent.recover(isolated, cid) == ("accepted", "123")


@pytest.mark.parametrize("body", [
    {}, [{"algoId": "123", "sCode": "0"}], [{"algoId": "123", "algoClOrdId": "wrong", "sCode": "0"}],
    [{"algoId": "123", "algoClOrdId": "tg123", "sCode": "0", "instId": "BTC-USDT-SWAP"}],
    {"code": "1", "data": [{"algoId": "123", "algoClOrdId": "tg123", "sCode": "0"}]},
    [{"algoId": "123", "algoClOrdId": "tg123"}],
    [{"algoId": "0", "algoClOrdId": "tg123", "sCode": "0"}],
    [{"algoId": "", "algoClOrdId": "tg123", "sCode": "DuplicateClientId"}],
])
def test_ambiguous_reply_does_not_release(body):
    assert placement(json.dumps(body), "tg123", INST, "long") == (None, False)


def test_crash_after_send_retains_reservations_and_can_attach_by_client_id(isolated, monkeypatch):
    sends = []
    def crash(sym, st, reserved):
        assert cycle._load_pending()[INST]["trigger_client_id"] == st["trigger_client_id"]
        assert intent.begin_send(isolated, st["trigger_client_id"])
        sends.append(st["trigger_client_id"])
        raise SystemExit("interrupted between exchange submission and local response")
    monkeypatch.setattr(cycle, "place_rule_trigger", crash)
    with pytest.raises(SystemExit):
        cycle.register_rule_setups([TRADE], now=1000)
    cid, = sends
    st = cycle._load_pending()[INST]
    assert st["margin"] == cycle.MAX_TRADE_MARGIN and st["risk"] > 0
    assert cycle._trigger_reserved_margin() == cycle.MAX_TRADE_MARGIN
    assert cycle._open_risk_usdt([]) >= st["risk"]
    # The channel survives identical/new signals, market expiry, retiring the ticker and a breaker.
    cycle.register_rule_setups([TRADE], now=1100)
    cycle.register_rule_setups([dict(TRADE, plan=dict(TRADE["plan"], entry_price=71.0))], now=1200)
    cycle.process_rule_triggers(now=100000)
    monkeypatch.setattr(cycle, "_entry_block_reason", lambda *a: "retired")
    cycle._retire_ineligible_pending()
    cycle.cancel_resting_entries("breaker")
    assert cycle._load_pending()[INST]["trigger_client_id"] == cid
    assert sends == [cid]
    seen = []
    def lookup(*, client_id):
        seen.append(client_id)
        return {"code": "0", "data": [{"instId": INST, "posSide": "long", "ordType": "trigger",
                                      "algoClOrdId": cid, "algoId": "5432"}]}
    monkeypatch.setattr(cycle, "_trigger_algo_detail", lookup)
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda _: {"5432"})
    cycle.mark_trigger_fills()  # this runs even if the breaker status is unknown
    assert seen == [cid] and cycle._load_pending()[INST]["algo_id"] == "5432"


def test_pre_send_abort_falls_back_but_explicit_denial_after_submit_never_polls(isolated, monkeypatch):
    captured = []
    def stopped_before_send(sym, st, reserved):
        captured.append(st["trigger_client_id"])
        raise OSError("bridge did not start")
    monkeypatch.setattr(cycle, "place_rule_trigger", stopped_before_send)
    st = cycle.register_rule_setups([TRADE], now=1000)[INST]
    assert st["mode"] == "poll" and not st.get("trigger_client_id")
    assert not intent.begin_send(isolated, captured[0])
    cycle._save_pending({})
    def denied(sym, st, reserved):
        cid = st["trigger_client_id"]
        assert intent.begin_send(isolated, cid)
        body = json.dumps([{"algoClOrdId": cid, "algoId": "", "sCode": "51008"}])
        algo, rejected = placement(body, cid, INST, st["side"])
        intent.settle(isolated, cid, algo, rejected=rejected)
        return None, 0
    monkeypatch.setattr(cycle, "place_rule_trigger", denied)
    assert not cycle.register_rule_setups([TRADE], now=2000)
    assert not cycle._load_pending()


def test_unreadable_or_unwritable_pending_never_starts_trigger(isolated, monkeypatch):
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda *args: pytest.fail("sent without durable intent"))
    cycle.RULES_PENDING_FILE.write_text("{broken", encoding="utf8")
    assert not cycle.register_rule_setups([TRADE], now=1000)
    assert cycle.RULES_PENDING_FILE.read_text("utf8") == "{broken"
    cycle.RULES_PENDING_FILE.write_text("{}", encoding="utf8")
    monkeypatch.setattr(cycle, "_save_pending", lambda *_: False)
    assert not cycle.register_rule_setups([TRADE], now=1000)


@pytest.mark.parametrize("suffix", [".trigger-intents.sqlite3", ".market-intents.sqlite3"])
def test_missing_primary_with_existing_send_journal_blocks_new_orders(isolated, monkeypatch, suffix):
    journal = cycle.RULES_PENDING_FILE.with_suffix(suffix)
    intent.prepare(journal, prefix="tg" if suffix.startswith(".trigger") else "mk")
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda *args: pytest.fail("sent without original ledger"))
    assert not cycle.register_rule_setups([TRADE], now=1000)
    assert not cycle.RULES_PENDING_FILE.exists()
    with pytest.raises(ValueError, match="主账缺失"):
        cycle._load_pending()


@pytest.mark.parametrize("bad", [[], {"mode": "trigger_submitting", "symbol": "SOL", "side": "long"},
                                  {"market_order_id": "123"}, {"mode": "poll", "symbol": "SOL", "side": "long"}])
def test_malformed_record_never_replaced_or_sent(isolated, monkeypatch, bad):
    before = json.dumps({INST: bad})
    cycle.RULES_PENDING_FILE.write_text(before, "utf8")
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda *args: pytest.fail("overwrote broken plan"))
    assert not cycle.register_rule_setups([TRADE], now=1000)
    assert cycle.RULES_PENDING_FILE.read_text("utf8") == before


def test_first_boot_primary_exists_before_journal(isolated, monkeypatch):
    real_prepare = intent.prepare
    def check_first(path, *, prefix):
        assert cycle.RULES_PENDING_FILE.exists() and not path.exists()
        assert cycle._load_pending() == {}
        return real_prepare(path, prefix=prefix)
    monkeypatch.setattr(intent, "prepare", check_first)
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda *args: (None, 0))
    st = cycle.register_rule_setups([TRADE], now=1000)[INST]
    assert st["mode"] == "poll"


@pytest.mark.parametrize("prepass", [True, False])
def test_recovered_prepared_after_withdrawal_cannot_become_poll(isolated, monkeypatch, prepass):
    def stop_controller(sym, st, reserved):
        raise SystemExit("parent stopped before child send fence")
    monkeypatch.setattr(cycle, "place_rule_trigger", stop_controller)
    with pytest.raises(SystemExit):
        cycle.register_rule_setups([TRADE], now=1000)
    recover = intent.recover
    def unreadable(*args):
        raise OSError("journal temporarily unavailable")
    monkeypatch.setattr(intent, "recover", unreadable)
    cycle.register_rule_setups([{"symbol": "SOL", "system": "crypto", "outcome": "wait"}], now=1001)
    old = cycle._load_pending()[INST]
    assert old["cancel_reason"] and old["trigger_client_id"]
    monkeypatch.setattr(intent, "recover", recover)
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda _: 70.5)
    if prepass:
        cycle.mark_trigger_fills()
    cycle.process_rule_triggers(now=1002)
    assert cycle._load_pending() == {}
    assert not intent.begin_send(isolated, old["trigger_client_id"])


@pytest.mark.parametrize("suffix", [".trigger-intents.sqlite3", ".market-intents.sqlite3"])
def test_position_guard_and_order_entry_agree_on_missing_primary(isolated, monkeypatch, suffix):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("guard_pending_ledger", Path(cycle.__file__).with_name("trade_guard.py"))
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", isolated.parent / "rules_pending.json")
    monkeypatch.setattr(guard, "BASE", isolated.parent)
    monkeypatch.setattr(guard, "STATE_FILE", isolated.parent / "trade_state.json")
    monkeypatch.setattr(guard, "load_state", lambda: {})
    monkeypatch.setattr(guard, "_recent_fills", lambda *_: [])
    monkeypatch.setattr(guard, "_plan_matches", lambda *_: True)
    pos = {"posSide": "long", "cTime": 100000, "pos": 1, "avgPx": 70.5}
    assert not guard._trigger_pending(INST, "long")
    intent.prepare(cycle.RULES_PENDING_FILE.with_suffix(suffix), prefix="tg")
    assert guard.position_owner(INST, pos) == "unknown"
    with pytest.raises(ValueError, match="主账缺失"):
        cycle._load_pending()
    cycle.RULES_PENDING_FILE.write_text(json.dumps({INST: {"mode": "trigger_submitting"}}), "utf8")
    assert guard.position_owner(INST, pos) == "unknown"
    monkeypatch.setattr(guard, "load_state", lambda: {"owned": {INST + "|long": {"cTime": 100000, "sz": 1}}})
    assert guard.position_owner(INST, pos) == "system"
