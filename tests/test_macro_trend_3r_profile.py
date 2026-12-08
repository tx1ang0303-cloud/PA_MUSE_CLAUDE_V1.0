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
from test_r26_brooks_rules import _frame, _feats
from pa_agent.ai import decision_nodes as dn, kline_features as kf, market_features as mf
from pa_agent.ai.decision_nodes import NodeFill, PreflightResult
from pa_agent.util import trade_metrics as tm


def test_r60_default_profile_is_macro_trend_3r_when_env_unset(monkeypatch):
    monkeypatch.delenv("PA_ENTRY_PROFILE", raising=False)
    monkeypatch.delenv("PA_CRYPTO_ENABLED", raising=False)
    assert brooks_rules.macro_trend_3r_profile_enabled()
    assert cycle.crypto_entries_enabled() is True
    assert cycle.CONFIG_VERSION == "2026-12-08-r6.1.5"


def test_macro_trend_3r_decide_emits_3r_trade_end_to_end(monkeypatch):
    """Regression test: 3.0R TP1 must NOT be rejected by trade_metrics 2.00:1 legacy cap."""
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    monkeypatch.setenv(tm.EQUATION_COSTS_ENV, "1")
    # Uptrend bars so 520 MA (MA5 > MA20) passes, pullback low=98.8 (>1.0% stop from 100.41), origin high=102.5 (>1R)
    bars_ohlc = [
        (100.0, 100.4, 99.9, 100.35),
        (100.2, 100.3, 98.8, 99.5),
        (100.5, 100.6, 99.2, 99.8),
        (101.0, 102.5, 100.8, 102.0),
    ] + [(98.0 - i * 0.1, 98.5 - i * 0.1, 97.5 - i * 0.1, 98.0 - i * 0.1) for i in range(30)]
    f = _frame(bars_ohlc, ema=99.5, atr=0.8)

    monkeypatch.setattr(dn, "check_preflight_data", lambda fr: PreflightResult(True, "ok", None))
    monkeypatch.setattr(dn, "judge_direction", lambda fr: ("bullish", NodeFill("2.3", "是", "x", "K8-K1")))
    monkeypatch.setattr(dn, "judge_always_in", lambda fr, **kw: NodeFill("2.4", "是", "判定为AIL（结构确认，强AIL）", "K8-K1", branch="AIL"))
    monkeypatch.setattr(dn, "judge_momentum_strength", lambda fr, direction=None: NodeFill("2.5", "是", "x", "K8-K1", branch="强"))
    monkeypatch.setattr(mf, "compute_simple_market_features", lambda fr: _feats())
    monkeypatch.setattr(kf, "compute_kline_geometry_features", lambda fr: [SimpleNamespace(seq=1)])
    monkeypatch.setattr(dn, "judge_signal_bar_direction", lambda seq, side, geo: NodeFill("9.2", "是", "ok", "K1"))
    monkeypatch.setattr(dn, "judge_signal_bar_length", lambda seq, geo: NodeFill("9.3", "否", "ok", "K1"))

    htf_4h = {"above": True, "below": False, "align_bull": True, "align_bear": False}
    htf_1d = {"above": True, "below": False, "align_bull": True, "align_bear": False}
    res = brooks_rules.decide(f, tick=0.01, stance="均衡", htf_4h_ma=htf_4h, htf_1d_ma=htf_1d)
    assert res["outcome"] == "trade", f"Expected trade, got {res['outcome']}: {res['reason']}"
    plan = res["plan"]
    assert plan["entry_profile"] == "macro_trend_3r"
    assert plan["pullback"] is False
    assert plan["stop_stages"] == []
    assert plan["take_profit_price_2"] is None
    assert plan["take_profit_price_3"] is None
    assert plan["stop_pct"] >= 0.01
    assert plan["rr"] == pytest.approx(3.0, abs=0.02)

    # Also verify HTF gate blocks when 4H or 1D does not align
    res_wait = brooks_rules.decide(f, tick=0.01, stance="均衡",
                                   htf_4h_ma={"above": False, "below": True, "align_bull": False, "align_bear": True},
                                   htf_1d_ma=htf_1d)
    assert res_wait["outcome"] == "wait"
    assert res_wait["plan"] is None
    assert res_wait["macro_context"]["4h"] == {"available": True, "aligned": False}
    assert res_wait["macro_context"]["1d"] == {"available": True, "aligned": True}
    import pa_rules_run as runner
    bearish_4h = {"align_bull": False, "align_bear": True}
    runner._attach_macro_probe(res_wait, f, .01, None, "均衡", None, bearish_4h, htf_1d)
    assert res_wait["outcome"] == "wait" and res_wait["plan"] is None
    probe = res_wait["macro_probe"]
    assert probe["status"] == "evaluated" and probe["downstream_outcome"] == "trade"
    assert probe["reference"]["entry_price"] == plan["entry_price"]
    assert probe["reference"]["stop_loss_price"] == plan["stop_loss_price"]
    observer = brooks_rules.decide(f, tick=.01, stance="均衡", htf_4h_ma=bearish_4h,
                                 htf_1d_ma=htf_1d, _macro_probe=True)
    assert observer["outcome"] == "observe" and observer["research_only"] is True
    assert observer["plan"] is None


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
    assert cycle.risk_usdt_for(0.5) == pytest.approx(5.0)
    assert cycle.risk_usdt_for(0.25) == pytest.approx(5.0)
    assert cycle.day_risk_limit() == pytest.approx(15.0)
    monkeypatch.delenv("PA_DAILY_LOSS_LIMIT_USDT", raising=False)
    assert cycle.breaker_loss_limit() == pytest.approx(30.0)
    monkeypatch.setenv("PA_DAILY_LOSS_LIMIT_USDT", "25")
    assert cycle.breaker_loss_limit() == pytest.approx(25.0)
    monkeypatch.delenv("PA_DAILY_LOSS_LIMIT_USDT", raising=False)
    rm = cycle.risk_margin(
        {"entry_price": 100.0, "stop_loss_price": 99.0, "trade_confidence": 80},
        is_long=True, factor=0.5, lev_mult=2.0, max_lever=50,
    )
    assert rm is not None and rm[1] == 20
    assert int(bridge.dynamic_leverage(True, 100.0, 99.0, 80, mult=2.0, max_lever=50)) == 20
    assert cycle._entry_block_reason("BTC-USDT-SWAP", range_entry=True) is not None
    assert cycle._entry_block_reason("BTC-USDT-SWAP", range_entry=False) is None


@pytest.mark.parametrize("source, shadow, evaluate, submit", [
    ("rules", False, True, True),
    ("off", False, False, False),
    ("off", True, True, False),
    ("llm", True, False, False),
    ("typo", True, False, False),
])
def test_dispatch_preserves_protection(monkeypatch, tmp_path, source, shadow, evaluate, submit):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", source)
    monkeypatch.setattr(cycle, "RULES_SHADOW", shadow)
    monkeypatch.setenv("PA_CRYPTO_ENABLED", "true")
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

    events = []
    for obj, names in (
        (cycle, ("_retire_ineligible_pending", "mark_trigger_fills", "manage_range_orders",
                 "process_rule_triggers", "register_rule_setups")),
        (cycle.trade_guard, ("reconcile_algos", "attach_missing_oco", "protect_manual_positions")),
    ):
        for n in names:
            monkeypatch.setattr(obj, n, lambda *a, key=n, **kw: events.append(key))
    monkeypatch.setattr(cycle.trade_guard, "breaker_status", lambda *a: events.append("breaker") or "ok")
    markets_called = []
    def capture_markets(m, todo, *, paired=None):
        markets_called.extend([m, paired] if paired else [m])
        return []
    monkeypatch.setattr(cycle, "_run_rules_market", capture_markets)
    monkeypatch.setattr(cycle, "run_range_rules", lambda *a, **kw: pytest.fail("range must not run in macro_trend_3r"))
    monkeypatch.setattr(cycle, "run_closed_stock_trend", lambda *a, **kw: pytest.fail("closed stock trend must not run"))

    assert cycle.main() == 0
    assert markets_called == (["stocks", "crypto4h", "crypto"] if evaluate else [])
    protection = ["_retire_ineligible_pending", "mark_trigger_fills", "manage_range_orders", "reconcile_algos",
                  "attach_missing_oco", "protect_manual_positions", "breaker"]
    assert events == protection + (["process_rule_triggers", "register_rule_setups", "process_rule_triggers"] if submit else [])
