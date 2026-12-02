"""结构区间的订单迁移、盘口延迟及成交后的保护。所有交易所回报都由测试提供。"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
from test_r30_range import INST, PLAN_L, PLAN_S, RANGE, _res, placer, rsb

_SYNC_RANGE = cycle._sync_range   # placer 默认替换对账；跨周期测试恢复真实实现


def setup_result(identity, *, plans=None):
    result = _res(plans=plans)
    if identity:
        result["range"]["structure_id"] = identity
    return result


@pytest.mark.parametrize("before, after", [(None, "A"), ("A", "B"), ("A", None)])
def test_change_replaces_identical_prices_and_preserves_same_structure(monkeypatch, rsb, placer, before, after):
    monkeypatch.setattr(cycle, "_order_detail", lambda inst, oid: {"ordId": oid, "state": "canceled", "accFillSz": "0"})
    cycle.register_range_setups([setup_result(before)], now=1000)
    cycle.register_range_setups([setup_result(before)], now=1300)
    assert not placer["cancelled"]
    cycle.register_range_setups([setup_result(after)], now=1600)
    orders = cycle._load_range()[INST]["orders"]
    assert [o[1] for o in placer["cancelled"]] == ["O1", "O2"]
    assert {o["ord_id"] for side in orders.values() for o in side} == {"O3", "O4"}
    assert all(o.get("structure_id") == after for side in orders.values() for o in side)


def test_unconfirmed_old_entry_blocks_other_side_and_survives_restart(monkeypatch, rsb, placer):
    buy = {"long": [dict(PLAN_L, range_tier="inner")]}
    sell = {"short": [dict(PLAN_S, range_tier="inner")]}
    cycle.register_range_setups([setup_result(None, plans=buy)], now=1000)
    detail = {"ordId": "O1", "state": "partially_filled", "accFillSz": "1"}
    monkeypatch.setattr(cycle, "_order_detail", lambda inst, oid: detail)
    cycle.register_range_setups([setup_result("B", plans=sell)], now=1300)
    monkeypatch.setattr(cycle, "_sync_range", _SYNC_RANGE)
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    for now in (1600, 1900, 2200):
        st = cycle.register_range_setups([setup_result("B", plans=sell)], now=now)[INST]
        assert st["orders"]["long"][0]["retiring_structure"]
        assert cycle._range_reserved_margin() == 25.0
        assert len(placer["placed"]) == 1
    detail.update(state="canceled", accFillSz="1", fillTime="1200000")
    monkeypatch.setattr(cycle.trade_guard, "_recent_history_rows", lambda: [], raising=False)
    cycle.register_range_setups([setup_result("B", plans=sell)], now=2500)
    assert len(placer["placed"]) == 1   # 成交已知，但持仓接口尚未反映
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1, "cTime": "1200000"}])
    monkeypatch.setattr(cycle, "_mark_owned", lambda *args: None)
    st = cycle.register_range_setups([setup_result("B", plans=sell)], now=2800)[INST]
    assert st["filled"]["long"]["sl"] == PLAN_L["stop_loss_price"]
    assert st["orders"]["short"][0]["structure_id"] == "B"


def test_completed_fill_disappears_only_after_matching_close(monkeypatch, rsb):
    order = {"ord_id": "O1", "structure_id": "A", "margin": 25.0}
    st = {"orders": {"long": [order]}, "filled": {}}
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    monkeypatch.setattr(cycle, "_order_detail", lambda inst, oid: {
        "ordId": oid, "state": "filled", "accFillSz": "3", "fillTime": "1100000"})
    close = {"instId": INST, "mgnMode": "isolated", "type": "2", "posSide": "short",
             "cTime": "1099000", "uTime": "1200000"}
    monkeypatch.setattr(cycle.trade_guard, "_recent_history_rows", lambda: [close], raising=False)
    cycle._sync_range(INST, st, 1300)
    assert st["orders"]["long"] == [order]
    close["posSide"] = "long"
    cycle._sync_range(INST, st, 1600)
    assert st == {"orders": {}, "filled": {}}


@pytest.mark.parametrize("mode", [None, "structure"])
def test_first_structure_cycle_protects_legacy_order_before_signals_run(monkeypatch, rsb, mode):
    if mode is None:
        monkeypatch.delenv("PA_RANGE_MODE", raising=False)
    else:
        monkeypatch.setenv("PA_RANGE_MODE", mode)
    old = {"ord_id": "old", "margin": 25, "placed": 1000}
    st = {"orders": {"long": [old]}, "filled": {}}
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    monkeypatch.setattr(cycle, "_order_detail", lambda inst, oid: {"ordId": oid, "state": "live", "accFillSz": "0"})
    cycle._sync_range(INST, st, 1300)
    assert st["orders"]["long"] == [old]


def test_runner_does_not_move_existing_exit_levels_after_structure_change(monkeypatch):
    st = {"range": dict(RANGE, structure_id="B"), "filled": {"long": {"structure_id": "A"}}}
    result = dict(setup_result("B"), push="bullish", k1_close=RANGE["high"])
    monkeypatch.setattr(cycle.trade_guard, "extend_runner", lambda *args: pytest.fail("旧仓的保护价不应调整"))
    cycle._maybe_release_runner(INST, st, result)


@pytest.mark.parametrize("mode", [None, "structure"])
def test_stock_observation_and_tradable_cycles_have_separate_outputs(monkeypatch, rsb, mode):
    if mode is None:
        monkeypatch.delenv("PA_RANGE_MODE", raising=False)
    else:
        monkeypatch.setenv("PA_RANGE_MODE", mode)
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", "rules")
    allowed = False
    monkeypatch.setattr(cycle, "range_entries_allowed", lambda: allowed)
    # 通过实际周期入口运行。市场、持仓和其他系统隔离在本测试之外。
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None))
    first = datetime(2026, 12, 2, 18, 3, tzinfo=timezone.utc)
    monkeypatch.setattr(cycle, "datetime", SimpleNamespace(now=lambda tz: first))
    monkeypatch.setattr(cycle, "ensure_okx_cli", lambda: True)
    monkeypatch.setattr(cycle, "get_selection", lambda market: [])
    monkeypatch.setattr(cycle, "POOL", [])
    monkeypatch.setattr(cycle, "RANGE_CRYPTO_ENABLED", False)
    monkeypatch.setattr(cycle, "STOCK_CLOSED_TREND_ENABLED", False)
    monkeypatch.setattr(cycle, "active_modes", lambda: [])
    monkeypatch.setattr(cycle, "MANUAL_BUSY", set())
    monkeypatch.setattr(cycle, "manual_busy_insts", lambda: set())
    monkeypatch.setattr(cycle, "live_pool_insts", lambda: set())
    for name in ("refresh_universe", "refresh_quota", "mark_trigger_fills", "manage_range_orders",
                 "flat_stocks_before_close", "cancel_due_closed_triggers", "flatten_closed_stock_trend",
                 "cancel_resting_entries", "process_rule_triggers"):
        monkeypatch.setattr(cycle, name, lambda *args: None)
    breaker = "ok"
    monkeypatch.setattr(cycle.trade_guard, "breaker_status", lambda *args: breaker)
    normal = rsb / "rules_out" / "stocks_range.json"
    normal.parent.mkdir()
    normal.write_text("previous-trade-file", encoding="utf-8")
    calls, registrations = [], []

    def run(cmd, timeout):
        observed = "--range-observe-only" in cmd
        output = Path(cmd[cmd.index("--out") + 1])
        calls.append((observed, output))
        if observed:
            assert cmd[cmd.index("--range-mode") + 1] == "structure"
        # 即便观察子进程异常地写出了 trade，也不能消费或打印这份结果。
        result = {"symbol": "SOXL", "outcome": "trade", "reason": "OBSERVE_SENTINEL" if observed else "TRADABLE"}
        output.write_text(json.dumps([result]), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cycle, "run", run)
    monkeypatch.setattr(cycle, "register_range_setups", registrations.append)
    assert cycle.main() == 0
    assert calls == [(True, normal.with_name("stocks_range_observe.json"))]
    assert normal.read_text(encoding="utf-8") == "previous-trade-file"
    assert not registrations and not (rsb / "rules_shadow.jsonl").exists()
    assert "OBSERVE_SENTINEL" not in (rsb / "auto_trade.log").read_text(encoding="utf-8")
    allowed = True
    breaker = "tripped"
    assert cycle.main() == 0
    assert calls[-1][0] and not registrations
    breaker = "ok"
    assert cycle.main() == 0
    assert calls[-1] == (False, normal)
    assert len(registrations) == 1 and registrations[0][0]["reason"] == "TRADABLE"


@pytest.mark.parametrize("mode, minute, enabled", [("fixed60", 0, True), ("structure", 5, True), ("structure", 0, False)])
def test_stock_observation_respects_mode_hour_and_switch(monkeypatch, rsb, mode, minute, enabled):
    monkeypatch.setenv("PA_RANGE_MODE", mode)
    monkeypatch.setattr(cycle, "RANGE_ENABLED", enabled)
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", "rules")
    monkeypatch.setattr(cycle, "range_entries_allowed", lambda: False)
    monkeypatch.setattr(cycle, "run_range_rules", lambda *a, **k: pytest.fail("unexpected analysis"))
    monkeypatch.setattr(cycle, "register_range_setups", lambda *a: pytest.fail("unexpected registration"))
    cycle._observe_stock_ranges_if_due(datetime(2026, 12, 2, 18, minute, tzinfo=timezone.utc))
