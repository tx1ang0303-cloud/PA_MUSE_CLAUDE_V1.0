"""Unit tests for macro_trend_3r positive-expectancy profile & PA_OKX_PROFILE safety guard."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
import sys

import pytest

import auto_trade_cycle as cycle
import brooks_rules
import pa_agent_bridge_live_soxl as bridge
import run_optimized_demo


def test_r50_default_profile_is_macro_trend_3r_when_env_unset(monkeypatch):
    monkeypatch.delenv("PA_ENTRY_PROFILE", raising=False)
    assert brooks_rules.macro_trend_3r_profile_enabled()
    assert cycle.CONFIG_VERSION == "2026-12-05-r5.0"


def test_okx_profile_env_routes_all_layers_to_demo(monkeypatch):
    monkeypatch.setenv("PA_OKX_PROFILE", "demo")
    assert cycle._okx_profile() == "demo"
    cmd_tp = bridge.build_tp_limit_cmd("BTC-USDT-SWAP", "long", 65000.0, 1.0)
    cmd_sl = bridge.build_sl_algo_cmd("BTC-USDT-SWAP", "long", 58000.0, 1.0)
    cmd_tg = bridge.build_trigger_entry_cmd("BTC-USDT-SWAP", {
        "side": "buy", "posSide": "long", "sz": 1.0,
        "entry_price": 60000.0, "stop_loss_price": 58800.0,
    })
    assert cmd_tp[:3] == ["okx", "--profile", "demo"]
    assert cmd_sl[:3] == ["okx", "--profile", "demo"]
    assert cmd_tg[:3] == ["okx", "--profile", "demo"]


def test_launcher_blocks_live_without_explicit_flag():
    rc = run_optimized_demo.main(["--profile", "live"])
    assert rc == 2


def test_macro_trend_3r_risk_leverage_and_range_block(monkeypatch):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    assert brooks_rules.macro_trend_3r_profile_enabled()
    # 1% per-trade risk & 3% daily circuit breaker on 500 USDT base margin
    assert cycle.risk_usdt_for(0.5) == pytest.approx(5.0)
    assert cycle.risk_usdt_for(0.25) == pytest.approx(5.0)
    assert cycle.day_risk_limit() == pytest.approx(15.0)
    # Max 20x leverage cap enforced end-to-end (both cycle estimator and bridge dynamic_leverage)
    rm = cycle.risk_margin(
        {"entry_price": 100.0, "stop_loss_price": 99.0, "trade_confidence": 80},
        is_long=True, factor=0.5, lev_mult=2.0, max_lever=50,
    )
    assert rm is not None and rm[1] == 20
    assert int(bridge.dynamic_leverage(True, 100.0, 99.0, 80, mult=2.0, max_lever=50)) == 20
    # Negative-expectancy range entries blocked
    assert cycle._entry_block_reason("BTC-USDT-SWAP", range_entry=True) is not None
    assert cycle._entry_block_reason("BTC-USDT-SWAP", range_entry=False) is None


def test_macro_trend_3r_main_skips_range_and_runs_4h_plus_1h(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", "rules")
    monkeypatch.setattr(cycle, "ensure_okx_cli", lambda: True)
    monkeypatch.setattr(cycle, "active_modes", lambda: ["stocks", "crypto"])
    held = cycle.POOL_BY_SYMBOL["BTC"]
    monkeypatch.setattr(cycle, "get_selection", lambda *a: [held])
    monkeypatch.setattr(cycle, "live_pool_insts", lambda: {held["inst"]})
    monkeypatch.setattr(cycle, "manual_busy_insts", lambda: set())
    monkeypatch.setattr(cycle, "symbols_for_pa", lambda items, limit=None: list(items)[:2])
    monkeypatch.setattr(cycle, "datetime", SimpleNamespace(now=lambda _: datetime(2026, 12, 2, 18, 1, tzinfo=timezone.utc)))
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2))
    for name in ("refresh_universe", "refresh_quota", "_retire_ineligible_pending", "mark_trigger_fills",
                 "manage_range_orders", "range_order_ids", "flat_stocks_before_close", "cancel_due_closed_triggers",
                 "flatten_closed_stock_trend", "_observe_stock_ranges_if_due", "process_rule_triggers",
                 "register_rule_setups"):
        monkeypatch.setattr(cycle, name, lambda *a, **kw: None)
    for name in ("cancel_stale_orders", "reconcile_algos", "protect_profits", "close_stale_positions",
                 "attach_missing_oco", "protect_manual_positions"):
        monkeypatch.setattr(cycle.trade_guard, name, lambda *a, **kw: None)
    monkeypatch.setattr(cycle.trade_guard, "breaker_status", lambda *a: "ok")

    markets_called = []
    monkeypatch.setattr(cycle, "_run_rules_market", lambda m, todo: markets_called.append(m) or [])
    monkeypatch.setattr(cycle, "run_range_rules", lambda *a, **kw: pytest.fail("range must not run in macro_trend_3r"))
    monkeypatch.setattr(cycle, "run_closed_stock_trend", lambda *a, **kw: pytest.fail("closed stock trend must not run"))

    assert cycle.main() == 0
    assert markets_called == ["crypto4h", "crypto"]
