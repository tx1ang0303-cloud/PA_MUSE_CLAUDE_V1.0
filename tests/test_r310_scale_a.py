"""2026-11-30 r3.10（A 档）。用户原话：“靠到我的量级大概要怎么调整，收益快，风险可控”“那就按A来先，师傅可以稍微再放大一些？4%？”。
每单打到止损（含成本）最多亏总额度的 4%（确认单 20 USDT）；每日熔断 60 → 90；当天已亏 + 所有在做的单打止损会亏的 + 新单
不超过 90（超了新单缩小，剩太少不做）；空单杠杆档位比多单低一档（r3.16）。所有交易所调用都打桩。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge
from test_r37_risk_sizing import DEC, R, _arg, _wire_guards


def _real_guard():
    spec = importlib.util.spec_from_file_location("trade_guard_r310", Path(__file__).resolve().parents[1] / "trade_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_tier_numbers():
    assert R == pytest.approx(20.0)                                                       # 确认单
    assert cycle.risk_usdt_for(cycle.RANGE_MARGIN_FACTOR) == pytest.approx(10.0)          # 提前 / 15m / 区间 / 休市股票
    assert cycle.risk_usdt_for(cycle.RULES_TRIAL_MARGIN_FACTOR) == pytest.approx(5.0)     # 试仓
    assert cycle.MAX_DAY_RISK_USDT == _real_guard().DAILY_LOSS_LIMIT == 90.0
    assert cycle.MAX_TOTAL_MARGIN == 500.0 and cycle.MAX_TRADE_MARGIN == 200.0


def test_short_leverage_is_one_notch_below_long():
    # r3.16（用户 2026-12-01“空单杠杆降一档”）：空单档位整体比多单低一档（逼空尾部风险无上限），LONG 不变
    assert bridge.SHORT_LEV_TIERS == ((0.003, 25), (0.01, 15), (0.02, 10), (0.035, 5), (1.0, 3))
    for d in (0.0025, 0.005, 0.015, 0.03):
        short = int(bridge.dynamic_leverage(False, 100.0, 100.0 * (1 + d), 60))
        long = int(bridge.dynamic_leverage(True, 100.0, 100.0 * (1 - d), 60))
        assert short < long, (d, short, long)
    # 强平距离照样封顶：止损 1% 时空单不超过 1 / (3 × 1% + 1%) = 25 倍
    assert int(bridge.dynamic_leverage(False, 100.0, 101.0, 60, mult=1.44)) <= 25


def test_day_risk_shrinks_or_skips(monkeypatch, tmp_path):
    calls = _wire_guards(monkeypatch, tmp_path, "TRIGGER_ALGO_ID=A1\n")
    monkeypatch.setattr(cycle, "_today_loss", lambda: 60.0)
    monkeypatch.setattr(cycle, "_open_risk_usdt", lambda all_pos: 15.0)
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    r = cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True, risk_factor=0.5)
    assert _arg(calls[0], "--risk-usdt") == pytest.approx(15.0) and r.risk_usdt == pytest.approx(15.0)   # 90-60-15
    monkeypatch.setattr(cycle, "_today_loss", lambda: 85.0)
    monkeypatch.setattr(cycle, "_open_risk_usdt", lambda all_pos: 4.5)
    assert cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True,
                                    risk_factor=0.5) is None                              # 只剩 0.5：不做
    assert len(calls) == 1
    assert "每天上限" in (tmp_path / "auto_trade.log").read_text(encoding="utf-8")


def test_open_risk_counts_system_positions_and_resting_orders(monkeypatch, tmp_path):
    state = tmp_path / "trade_state.json"
    state.write_text(json.dumps({"positions": {
        "SOL-USDT-SWAP|long": {"entry": 100.0, "sl": 99.0},
        "BTC-USDT-SWAP|short": {"entry": 95000.0, "sl": 95000.0}}}), encoding="utf-8")       # BTC 已挪到保本
    monkeypatch.setattr(cycle.trade_guard, "STATE_FILE", state, raising=False)
    monkeypatch.setattr(cycle, "_owner", lambda inst, p: "manual" if inst == "AVAX-USDT-SWAP" else "system")
    monkeypatch.setattr(cycle, "_load_pending", lambda: {"ETH-USDT-SWAP": {"algo_id": "A", "risk": 7.0},
                                                         "XRP-USDT-SWAP": {"note": "还没挂交易所触发单"}})
    monkeypatch.setattr(cycle, "_load_range", lambda: {"DOGE-USDT-SWAP": {"orders": {"long": [{"ord_id": "R"}]}}})
    pos = [{"inst": "SOL-USDT-SWAP", "posSide": "long", "pos": 1.0, "avgPx": 100.0},
           {"inst": "BTC-USDT-SWAP", "posSide": "short", "pos": 1.0, "avgPx": 95000.0},
           {"inst": "LINK-USDT-SWAP", "posSide": "long", "pos": 3.0, "avgPx": 20.0},     # 对不上记录：按一单确认单
           {"inst": "AVAX-USDT-SWAP", "posSide": "long", "pos": 9.0, "avgPx": 30.0}]     # 手动仓：不算
    ct_btc = cycle.POOL_BY_SYMBOL["BTC"]["ct_val"]
    expect = (1.0 * 1.0 * (1.0 + 0.0012 * 100)) + (1.0 * ct_btc * 0.0012 * 95000) + R + 7.0 + R / 2
    assert cycle._open_risk_usdt(pos) == pytest.approx(expect, rel=1e-6)


def test_resting_orders_remember_their_risk(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "guards_and_execute", lambda *a, **kw: SimpleNamespace(
        stdout="TRIGGER_ALGO_ID=T1\nRANGE_ORD_ID=R1\n", new_margin=12.5, risk_usdt=9.5))
    monkeypatch.setattr(cycle, "_rule_order_context", lambda sym, st, kind: (DEC, tmp_path / "d.json", "币-确认", 0.5))
    monkeypatch.setattr(cycle, "_range_decision_file", lambda sym, plan: (DEC, tmp_path / "r.json"))
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    st = {"side": "long"}
    assert cycle.place_rule_trigger(sol, st) == ("T1", 12.5) and st["risk"] == 9.5
    plan = {"order_direction": "做多"}
    assert cycle.place_range_order(sol, plan) == ("R1", 12.5) and plan["risk_usdt"] == 9.5
    assert '"risk": plan.get("risk_usdt")' in Path(cycle.__file__).read_text(encoding="utf-8")


# ── r3.10 审查修正 ───────────────────────────────────────────────────────────────────

from test_r32_history_closed import SUNDAY, _trade, rsb  # noqa: E402,F401  （rsb 是 fixture）


def test_each_trigger_is_saved_before_the_next(monkeypatch, rsb):  # noqa: F811
    # 审查发现：同一轮挂的几张触发单只在最后才存，后面的单算“在做的单”的风险时看不见前面的，合计会超过每天上限
    seen = []

    def fake(sym, st, reserved=0.0):
        seen.append(set(cycle._load_pending()))
        return "A%d" % len(seen), 12.5

    monkeypatch.setattr(cycle, "place_rule_trigger", fake)
    cycle.register_rule_setups([_trade("stocks1h", symbol=s) for s in ("SOXL", "TSLA", "PLTR")], now=SUNDAY.timestamp())
    assert len(seen) == 3 and "SOXL-USDT-SWAP" in seen[1] and {"SOXL-USDT-SWAP", "TSLA-USDT-SWAP"} <= seen[2]


def test_today_loss_uses_the_breaker_value_and_fails_closed(monkeypatch, tmp_path):
    import time as _t
    monkeypatch.setattr(cycle.trade_guard, "_LAST_SYSTEM_PNL", [-30.0, _t.time()], raising=False)
    monkeypatch.setattr(cycle.trade_guard, "daily_realized_pnl", lambda insts: pytest.fail("不该再查"))
    assert cycle._today_loss() == pytest.approx(30.0)                                       # 用熔断检查刚查到的
    monkeypatch.setattr(cycle.trade_guard, "_LAST_SYSTEM_PNL", [None, 0.0], raising=False)
    monkeypatch.setattr(cycle.trade_guard, "daily_realized_pnl", lambda insts: None)
    assert cycle._today_loss() is None
    calls = _wire_guards(monkeypatch, tmp_path, "TRIGGER_ALGO_ID=A1\n")
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    assert cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True,
                                    risk_factor=0.5) is None and not calls                 # 查不到：不做
    assert "查不到今天系统单的盈亏" in (tmp_path / "auto_trade.log").read_text(encoding="utf-8")


def test_open_risk_needs_the_matching_record_and_counts_realized_losses(monkeypatch, tmp_path):
    state = tmp_path / "trade_state.json"
    state.write_text(json.dumps({"positions": {
        "SOL-USDT-SWAP|long": {"entry": 100.0, "sl": 100.0, "ctime": 1000}}}), encoding="utf-8")   # 上一笔仓的保本记录
    monkeypatch.setattr(cycle.trade_guard, "STATE_FILE", state, raising=False)
    monkeypatch.setattr(cycle, "_owner", lambda inst, p: "system")
    monkeypatch.setattr(cycle, "_load_pending", lambda: {})
    monkeypatch.setattr(cycle, "_load_range", lambda: {})
    new_pos = [{"inst": "SOL-USDT-SWAP", "posSide": "long", "pos": 1.0, "avgPx": 100.0, "cTime": 999_000}]
    assert cycle._open_risk_usdt(new_pos) == pytest.approx(R)                               # 记录对不上：按满风险
    same = [{"inst": "SOL-USDT-SWAP", "posSide": "long", "pos": 1.0, "avgPx": 100.0, "cTime": 1000,
             "realized": -3.0}]                                                             # 内段止损已经亏了 3
    assert cycle._open_risk_usdt(same) == pytest.approx(3.0 + 0.0012 * 100)
