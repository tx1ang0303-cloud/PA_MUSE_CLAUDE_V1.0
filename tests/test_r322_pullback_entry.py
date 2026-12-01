"""2026-12-01 r3.22（用户“非强趋势单做突破回踩”，方案 A / 回踩信号棒约 1/3）：均衡档的非强趋势突破单，入场价从
「信号棒极值 ± 1 跳」改成「突破后回踩到信号棒内 PULLBACK_ENTRY_FRAC 深度」——吃更好的价、止损更近、盈亏比提升。
强趋势单（is_runner：§2.4 强 AIL + 放量）和保守档照旧在突破点追。实盘跑均衡档，所以这里显式传 stance='均衡'。"""
from __future__ import annotations

import brooks_rules as br
from test_r26_brooks_rules import _frame, _feats, judges, LONG_BARS  # noqa: F401  （judges 是 fixture）
from pa_agent.ai.market_features import HLCountState


def test_balanced_non_runner_enters_on_pullback(judges):
    # 均衡档 H2（judges 默认平量 → 非 runner）：入场回踩到信号棒 K1(100.0–100.4) 内约 1/3，不再是突破点 100.5
    r = br.decide(_frame(LONG_BARS), tick=0.1, stance="均衡")
    p = r["plan"]
    assert r["outcome"] == "trade" and p["runner"] is False
    assert p["entry_price"] == 100.3                 # 突破点 100.5 − 0.33×(100.4−99.9)，向下取整
    assert p["stop_loss_price"] == 99.5              # 结构止损不变（回撤低点 − 1 跳）
    assert p["take_profit_price"] == 101.5 and p["rr"] == 1.5   # 入场更优 → RR 从 1.0（追突破）升到 1.5


def test_aggressive_default_still_chases_breakout(judges):
    # 激进档（DEFAULT_STANCE）不回踩：入场仍是突破点 100.5（回踩只给均衡档的二次入场投机单）
    r = br.decide(_frame(LONG_BARS), tick=0.1)
    assert r["plan"]["entry_price"] == 100.5 and r["plan"]["rr"] == 1.0


def test_strong_runner_chases_even_in_balanced(judges, monkeypatch):
    # 均衡档但强趋势（§2.4 强 AIL + 放量达标 → is_runner）：照旧突破点追、不回踩，让 r3.18 末段跟踪吃大行情
    judges["mom"] = "是"
    monkeypatch.setattr(br, "volume_state", lambda bars, n=20: {"ratio": 3.0})   # 放量达标
    r = br.decide(_frame(LONG_BARS), tick=0.1, stance="均衡")
    p = r["plan"]
    assert p["entry_price"] == 100.5 and p["runner"] is True    # 突破点入场 + runner 末段跟踪


def test_conservative_does_not_pull_back(judges):
    # 保守档是最严格的趋势确认单，不回踩（前高 102 给 1.5R）
    bars = list(LONG_BARS)
    bars[3] = (100.8, 102.0, 100.6, 101.8)
    BULL_MA = {"ma5": 101.0, "ma10": 100.5, "ma20": 100.0, "above": True, "below": False,
               "align_bull": True, "align_bear": False}
    r = br.decide(_frame(bars), tick=0.1, stance="保守", trend_ma=BULL_MA)
    assert r["outcome"] == "trade" and r["plan"]["entry_price"] == 100.5   # 突破点，不回踩
