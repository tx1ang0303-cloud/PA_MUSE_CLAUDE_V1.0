"""The crypto switch controls scheduled entries, independent of inventory and protection."""
import sys
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle

BTC = "BTC-USDT-SWAP"
NVDA = "NVDA-USDT-SWAP"


def forbidden(*args, **kwargs):
    pytest.fail(f"unexpected entry or account access: {args!r}")


@pytest.fixture
def paused(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_CRYPTO_ENABLED", "false")
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", tmp_path / "rules.json")
    monkeypatch.setattr(cycle, "RANGE_STATE_FILE", tmp_path / "range.json")
    monkeypatch.setattr(cycle, "log", lambda *args: None)
    monkeypatch.setattr(cycle, "run", forbidden)
    monkeypatch.setattr(cycle, "okx_json", forbidden)


@pytest.mark.parametrize("value,allowed", [(None, True), ("true", True), ("1", True),
    (" YES ", True), ("On", True), ("False", False), ("0", False), ("off", False),
    ("no", False), ("", False), ("  ", False), ("treu", False)])
def test_market_schedule_and_final_gate_share_switch(monkeypatch, value, allowed):
    if value is None:
        monkeypatch.delenv("PA_CRYPTO_ENABLED", raising=False)
    else:
        monkeypatch.setenv("PA_CRYPTO_ENABLED", value)
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    monkeypatch.setenv("PA_STOCKS_ENABLED", "true")
    monkeypatch.setattr(cycle, "in_us_session", lambda *a: True)
    assert cycle.crypto_entries_enabled() == allowed
    assert cycle.active_modes() == (["stocks", "crypto"] if allowed else ["stocks"])
    assert (cycle._entry_block_reason(BTC) is None) == allowed
    assert cycle._entry_block_reason(NVDA) is None
    monkeypatch.setattr(cycle, "in_us_session", lambda *a: False)
    assert cycle.active_modes() == (["crypto"] if allowed else [])


@pytest.mark.parametrize("enabled", [True, False])
def test_both_macro_routes_and_stocks_run_independently(paused, monkeypatch, enabled):
    monkeypatch.setenv("PA_CRYPTO_ENABLED", str(enabled))
    monkeypatch.setenv("PA_STOCKS_ENABLED", "true")
    monkeypatch.setattr(cycle, "symbols_for_pa", lambda items, **kw: items)
    def market(name, todo, *, paired=None):
        assert todo
        assert all(x in (cycle.POOL_STOCKS if name == "stocks" else cycle.POOL_CRYPTO) for x in todo)
        return [name, paired] if paired else [name]
    monkeypatch.setattr(cycle, "_run_rules_market", market)
    # Also exercise stale explicit modes from callers outside active_modes().
    got = cycle.run_rules_shadow(cycle.POOL, ["stocks", "crypto"])
    assert got == (["stocks", "crypto4h", "crypto"] if enabled else ["stocks"])


@pytest.mark.parametrize("profile", ["macro_trend_3r", "legacy", "range_net_rr"])
def test_no_stale_plan_or_direct_scheduler_call_can_add_exposure(paused, monkeypatch, profile):
    monkeypatch.setenv("PA_ENTRY_PROFILE", profile)
    for name in ("place_rule_trigger", "execute_rule_setup", "_sync_range", "positions"):
        monkeypatch.setattr(cycle, name, forbidden)
    monkeypatch.setattr(cycle.trade_guard, "live_price", forbidden)
    assert cycle.run_range_rules("crypto") == []
    result = {"symbol": "BTC", "system": "crypto4h", "outcome": "trade", "plan": {"tier": "确认"}}
    cycle.register_rule_setups([result])
    assert not cycle._load_pending()
    cycle._save_pending({BTC: {"symbol": "BTC", "mode": "poll", "tier": "确认"}})
    cycle.process_rule_triggers()
    assert not cycle._load_pending()
    assert not cycle.register_range_setups([result])
    for kw in ({}, {"range_entry": True}, {"trigger_entry": True}, {"rule_market": True}):
        assert cycle.guards_and_execute(cycle.POOL_BY_SYMBOL["BTC"], {}, None, 10, 10, "确认", **kw) is None


def test_pause_retires_only_coin_entries_and_holds_unknown_until_reconciled(paused, monkeypatch):
    monkeypatch.setenv("PA_STOCKS_ENABLED", "true")
    valid = {"symbol": "NVDA", "algo_id": "stock"}
    coin = {"symbol": "BTC", "margin": 12, "algo_id": "old", "mode": "trigger"}
    cycle._save_pending({NVDA: valid, BTC: coin})
    requests = []
    terminal = False
    def cancel(inst, st, why):
        requests.append((inst, st["algo_id"]))
        return terminal
    monkeypatch.setattr(cycle, "_cancel_trigger", cancel)
    cycle._retire_ineligible_pending()
    held = cycle._load_pending()
    assert held[NVDA] == valid and "PA_CRYPTO_ENABLED" in held[BTC]["cancel_reason"]
    assert cycle._trigger_reserved_margin() == 12
    terminal = True
    cycle._retire_ineligible_pending()
    assert cycle._load_pending() == {NVDA: valid}
    assert requests == [(BTC, "old"), (BTC, "old")]


def test_pause_preserves_claim_when_trigger_fills_during_cancel(paused, monkeypatch, verified_trigger):
    cycle._save_pending({BTC: {"symbol": "BTC", "side": "long", "tier": "确认", "sz": 3,
                              "created": 100, "margin": 12, "mode": "trigger", "algo_id": "101"}})
    monkeypatch.setattr(cycle, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    verified_trigger(BTC, "101", "long", 3, 111000)
    monkeypatch.setattr(cycle, "positions", lambda _: [{"pos": 3, "posSide": "long", "cTime": 111000}])
    claims = []
    monkeypatch.setattr(cycle, "_mark_owned", lambda inst, side, *a, **kw: claims.append((inst, side)) or True)
    cycle._retire_ineligible_pending()
    assert claims == [(BTC, "long")] and not cycle._load_pending()


def test_pause_retires_range_order_without_flattening(paused, monkeypatch):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "legacy")
    filled = {"short": {"cTime": 90000, "at": 90}}
    cycle._save_range({BTC: {"orders": {"long": [{"ord_id": "r1", "margin": 12, "placed": 100}]},
                              "filled": filled, "symbol": "BTC"}})
    monkeypatch.setattr(cycle, "positions", lambda _: [{"posSide": "short", "pos": 2, "cTime": 90000}])
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda _: [{"ordId": "keep-tp"}])
    monkeypatch.setattr(cycle.trade_guard, "close_position_market", forbidden)
    requests, detail = [], {}
    monkeypatch.setattr(cycle, "_order_detail", lambda *a: detail)
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: requests.append((inst, o["ord_id"])))
    cycle.manage_range_orders(now=101)
    assert requests == [(BTC, "r1")] and cycle._range_reserved_margin() == 12
    detail.update(instId=BTC, ordId="r1", state="canceled", accFillSz="0")
    cycle.manage_range_orders(now=102)
    state = cycle._load_range()[BTC]
    assert not state["orders"] and state["filled"] == filled


def test_paused_coin_reaches_all_guards_before_breaker_even_with_no_active_modes(paused, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2))
    monkeypatch.setattr(cycle, "in_us_session", lambda *a: False)
    monkeypatch.setattr(cycle, "ensure_okx_cli", lambda: True)
    monkeypatch.setattr(cycle, "get_selection", lambda mode: [])
    events = []
    def live():
        events.append("snapshot")
        return {BTC} if "mark_trigger_fills" in events else set()
    monkeypatch.setattr(cycle, "live_pool_insts", live)
    for name in ("refresh_universe", "_retire_ineligible_pending", "mark_trigger_fills", "manage_range_orders",
                 "range_order_ids", "flat_stocks_before_close", "cancel_due_closed_triggers",
                 "flatten_closed_stock_trend", "_observe_stock_ranges_if_due"):
        monkeypatch.setattr(cycle, name, lambda *a, n=name, **kw: events.append(n))
    guards = ["cancel_stale_orders", "reconcile_algos", "protect_profits", "close_stale_positions",
              "attach_missing_oco", "protect_manual_positions"]
    for name in guards:
        monkeypatch.setattr(cycle.trade_guard, name, lambda inst, *a, n=name, **kw: events.append((inst, n)))
    totals = {}
    monkeypatch.setattr(cycle, "refresh_quota", lambda ids: totals.update(quota=ids))
    def breaker(ids, log):
        totals.update(breaker=ids)
        events.append("breaker")
        return "unknown"
    monkeypatch.setattr(cycle.trade_guard, "breaker_status", breaker)
    assert not cycle.active_modes()
    assert cycle.main() == 0
    assert BTC in totals["quota"] and BTC in totals["breaker"]
    assert events.index("_retire_ineligible_pending") < events.index("mark_trigger_fills")
    assert events.index("manage_range_orders") < events.index("snapshot") and events.count("snapshot") == 1
    for name in guards:
        assert events.index("mark_trigger_fills") < events.index((BTC, name)) < events.index("breaker")
