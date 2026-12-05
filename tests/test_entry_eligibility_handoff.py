"""R4 configuration changes only retire resting entry orders; existing positions keep their protection."""

from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import brooks_rules


CORE = "BTC-USDT-SWAP"
RETIRED = "ARB-USDT-SWAP"


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", tmp_path / "pending.json")
    monkeypatch.setattr(cycle, "RANGE_STATE_FILE", tmp_path / "range.json")
    monkeypatch.setattr(cycle, "log", lambda *_: None)
    monkeypatch.setattr(brooks_rules, "TRIAL_ENABLED", False)
    arb = dict(cycle.POOL_BY_SYMBOL["BTC"], inst=RETIRED, symbol="ARB", active=False)
    pool = [s for s in cycle.POOL if s["inst"] != RETIRED] + [arb]
    monkeypatch.setattr(cycle, "POOL", pool)
    monkeypatch.setitem(cycle.POOL_BY_SYMBOL, "ARB", arb)


def test_upgrade_retires_only_ineligible_entries_and_keeps_uncertain_algo(storage, monkeypatch):
    legitimate = {"symbol": "ETH", "tier": "提前", "algo_id": "valid"}
    cycle._save_pending({
        CORE: {"symbol": "BTC", "tier": "试仓", "entry": 100, "mode": "poll"},
        RETIRED: {"symbol": "ARB", "tier": "确认", "algo_id": "old", "margin": 24},
        "ETH-USDT-SWAP": legitimate,
    })
    calls = []
    def cancel(inst, st, why):
        if not st.get("algo_id"):
            return True
        calls.append((inst, st["algo_id"]))
        return len(calls) > 1
    monkeypatch.setattr(cycle, "_cancel_trigger", cancel)
    cycle._retire_ineligible_pending()
    pending = cycle._load_pending()
    assert CORE not in pending
    assert pending[RETIRED]["cancel_reason"] and cycle._trigger_reserved_margin() == 24
    assert pending["ETH-USDT-SWAP"] == legitimate
    cycle._retire_ineligible_pending()
    assert cycle._load_pending() == {"ETH-USDT-SWAP": legitimate}
    assert calls == [(RETIRED, "old"), (RETIRED, "old")]


def test_stale_inputs_cannot_start_new_orders(storage, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("ineligible entry reached execution")
    monkeypatch.setattr(cycle, "place_rule_trigger", forbidden)
    monkeypatch.setattr(cycle, "execute_rule_setup", forbidden)
    monkeypatch.setattr(cycle.trade_guard, "live_price", forbidden)
    monkeypatch.setattr(cycle, "_sync_range", forbidden)
    saved = {"symbol": "BTC", "tier": "确认", "system": "crypto", "entry": 100}
    cycle._save_pending({CORE: saved})
    cycle.register_rule_setups([
        {"symbol": "BTC", "system": "crypto", "outcome": "trade", "plan": {"tier": "试仓"}},
        {"symbol": "ARB", "system": "crypto", "outcome": "trade", "plan": {"tier": "确认"}},
    ])
    assert cycle._load_pending() == {CORE: saved}
    cycle._save_pending({CORE: dict(saved, tier="试仓")})
    cycle.process_rule_triggers()
    assert cycle._load_pending() == {}
    assert cycle.register_range_setups([{"symbol": "ARB", "outcome": "trade"}]) == {}
    for sym, tier in [("BTC", "币-试仓"), ("ARB", "币-确认")]:
        assert cycle.guards_and_execute(cycle.POOL_BY_SYMBOL[sym], {}, None, 10, 10, tier) is None


def test_unreadable_range_state_blocks_trend_entries_with_unknown_account_reservations(storage, monkeypatch):
    cycle.RANGE_STATE_FILE.write_text("{", encoding="utf-8")
    monkeypatch.setattr(cycle, "positions", lambda *_: pytest.fail("entry reached the account"))
    assert cycle.guards_and_execute(cycle.POOL_BY_SYMBOL["BTC"], {}, None, 10, 10, "币-确认") is None
    assert cycle.RANGE_STATE_FILE.read_text(encoding="utf-8") == "{"


def test_retired_range_keeps_unknown_order_and_leaves_held_position_alone(storage, monkeypatch):
    held = {"posSide": "short", "pos": 2.0, "cTime": 90000}
    managed = {"short": {"cTime": 90000, "at": 90}}
    cycle._save_range({RETIRED: {"symbol": "ARB", "orders": {
        "long": [{"ord_id": "entry-1", "margin": 12, "placed": 100}]}, "filled": managed}})
    monkeypatch.setattr(cycle, "positions", lambda _: [held])
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda _: [{"ordId": "user-tp"}])
    detail = {}
    monkeypatch.setattr(cycle, "_order_detail", lambda *_: detail)
    requests = []
    def cancel(inst, order, why):
        requests.append((inst, order["ord_id"]))
        return True
    monkeypatch.setattr(cycle, "_cancel_range_order", cancel)
    for now in range(101, 105):
        cycle.manage_range_orders(now=now)
    assert cycle._range_reserved_margin() == 12
    assert cycle._load_range()[RETIRED]["filled"] == managed
    assert requests == [(RETIRED, "entry-1")] * 4
    detail.update(ordId="entry-1", instId=RETIRED, state="canceled", accFillSz="0")
    cycle.manage_range_orders(now=105)
    state = cycle._load_range()[RETIRED]
    assert not state["orders"] and state["filled"] == managed
    assert cycle._range_reserved_margin() == 0


@pytest.mark.parametrize("handler", ["_retire_ineligible_pending", "process_rule_triggers"])
@pytest.mark.parametrize("matching_child", [True, False])
@pytest.mark.parametrize("inst, source", [(RETIRED, "rules"), (CORE, "off"), (CORE, "typo")])
def test_failed_retirement_cancel_queries_linked_child(storage, monkeypatch, handler, matching_child, inst, source):
    """A cancel racing a fill must distinguish the linked child from an unrelated same-side holding."""
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", source)
    cycle._save_pending({inst: {"symbol": inst.split("-")[0], "side": "long", "tier": "试仓" if source == "rules" else "确认",
                                  "created": 100, "sz": 3, "margin": 12, "mode": "trigger", "algo_id": "101"}})
    monkeypatch.setattr(cycle, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=""))
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda _: set())
    monkeypatch.setattr(cycle, "_trigger_algo_row", lambda *a: {
        "instId": inst, "algoId": "101", "ordType": "trigger", "side": "buy",
        "posSide": "long", "state": "effective", "ordId": "201",
    })
    child = {"instId": inst, "ordId": "201" if matching_child else "other", "side": "buy",
             "posSide": "long", "accFillSz": "3", "state": "filled", "cTime": "110000", "fillTime": "111000"}
    def get_child(*args):
        if args in (("swap", "fills", "--instId", inst),
                    ("swap", "fills", "--instId", inst, "--ordId", "201")):
            return [{"instId": inst, "ordId": "201", "tradeId": "301", "posSide": "long",
                     "side": "buy", "fillSz": "3", "fillTime": "111000"}]
        assert args == ("swap", "get", "--instId", inst, "--ordId", "201")
        return [child]
    monkeypatch.setattr(cycle, "okx_json", get_child)
    monkeypatch.setattr(cycle, "positions", lambda _: [{"pos": 3, "posSide": "long", "cTime": 111000}])
    claims = []
    def record_claim(inst, side, *_a, **_kw):
        claims.append((inst, side))
        return True
    monkeypatch.setattr(cycle, "_mark_owned", record_claim)
    getattr(cycle, handler)()
    if matching_child:
        assert claims == [(inst, "long")]
        assert not cycle._load_pending()
    else:
        assert not claims
        assert cycle._load_pending()[inst]["cancel_reason"]
        assert cycle._trigger_reserved_margin() == 12


@pytest.mark.parametrize("source", ["off", "llm", "typo"])
def test_disabled_source_retires_poll_but_keeps_unresolved_trigger(storage, monkeypatch, source):
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", source)
    other = "ETH-USDT-SWAP"
    cycle._save_pending({
        CORE: {"symbol": "BTC", "tier": "确认", "entry": 100, "mode": "poll"},
        other: {"symbol": "ETH", "tier": "确认", "algo_id": "legacy", "margin": 24, "risk": 3},
    })
    attempts = []
    def cancel(inst, st, reason):
        if not st.get("algo_id"):
            return True
        assert reason == "规则入场已暂停"
        attempts.append((inst, st["algo_id"]))
        return len(attempts) > 1
    monkeypatch.setattr(cycle, "_cancel_trigger", cancel)
    cycle._retire_ineligible_pending()
    pending = cycle._load_pending()
    assert set(pending) == {other}
    assert pending[other]["cancel_reason"] == "规则入场已暂停"
    assert cycle._trigger_reserved_margin() == 24
    assert pending[other]["risk"] == 3
    cycle._retire_ineligible_pending()
    assert not cycle._load_pending()
    assert attempts == [(other, "legacy"), (other, "legacy")]


@pytest.mark.parametrize("source", ["off", "llm", "typo"])
def test_disabled_source_blocks_execution_outside_main(storage, monkeypatch, source):
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", source)
    def forbidden(*_a, **_kw):
        pytest.fail("paused source reached new order execution")
    monkeypatch.setattr(cycle, "place_rule_trigger", forbidden)
    monkeypatch.setattr(cycle, "execute_rule_setup", forbidden)
    monkeypatch.setattr(cycle, "run", forbidden)
    monkeypatch.setattr(cycle, "positions", forbidden)
    monkeypatch.setattr(cycle.trade_guard, "live_price", forbidden)
    incoming = {"symbol": "BTC", "system": "crypto", "outcome": "trade", "plan": {"tier": "确认"}}
    cycle.register_rule_setups([incoming])
    assert not cycle._load_pending()
    cycle._save_pending({CORE: {"symbol": "BTC", "tier": "确认", "mode": "poll"}})
    cycle.process_rule_triggers()
    assert not cycle._load_pending()
    for range_entry in (False, True):
        assert cycle._entry_block_reason(CORE, range_entry=range_entry) == "规则入场已暂停"
        assert cycle.guards_and_execute(cycle.POOL_BY_SYMBOL["BTC"], {}, None, 10, 10, "币-确认",
                                        range_entry=range_entry) is None
