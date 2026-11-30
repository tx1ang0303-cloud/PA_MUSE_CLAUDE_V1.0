"""2026-11-30 r3.10（A 档）。用户原话：“靠到我的量级大概要怎么调整，收益快，风险可控”“那就按A来先，师傅可以稍微再放大一些？4%？”。
每单打到止损（含成本）最多亏总额度的 4%（确认单 20 USDT）；每日熔断 60 → 90；当天已亏 + 所有在做的单打止损会亏的 + 新单
不超过 90（超了新单缩小，剩太少不做）；空单杠杆档位和多单一样。所有交易所调用都打桩。"""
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


def test_short_leverage_matches_long():
    for d in (0.0025, 0.005, 0.015, 0.03):
        assert bridge.dynamic_leverage(False, 100.0, 100.0 * (1 + d), 60) == \
            bridge.dynamic_leverage(True, 100.0, 100.0 * (1 - d), 60)
    # 强平距离照样封顶：止损 1% 时杠杆不超过 1 / (3 × 1% + 1%) = 25 倍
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
    monkeypatch.setattr(cycle, "_load_range", lambda: {"DOGE-USDT-SWAP": {"orders": {"long": {"ord_id": "R"}}}})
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
