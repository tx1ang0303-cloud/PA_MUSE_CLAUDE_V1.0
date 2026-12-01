"""2026-12-01 r3.24 对抗式深度审计修复的回归测试。
覆盖本版新增的行为：
- P0-1：非试仓突破单加 breakout_quality（failed/wick_probe 不追）+ 信号棒量比闸（< 1.0 不追）。
- P1-2/3：区间系统 §2.4 有弱/中 AIL/AIS 趋势时只挂顺 Always-In 腿、不 fade 逆势腿；纯震荡（无 Always-In）仍按 r3.21 双吃。
- P0-2（配套）：成交记录没截断（< 100 条）时，价格邻近计划的回退照旧把仓位判系统（截断时判手动的断言在 test_r322_breaker_system_only）。
- P2-3：SELECTION_FILE 可由 env 覆盖。
其余改动（P1-1 保本必记 / P1-5 孤儿只认 CLI tag / P1-4 检测失败不解锁 / P2-1 止损覆盖张数）在各自原测试里更新了断言。"""
from __future__ import annotations

import time as _time
from pathlib import Path

import brooks_rules as br
from test_r26_brooks_rules import LONG_BARS, _feats, judges  # noqa: F401
from test_r26_brooks_rules import _frame as _tframe
from test_r30_range import _rows, pa  # noqa: F401
from test_r30_range import _frame as _rframe
from test_r322_breaker_system_only import INST as BINST
from test_r322_breaker_system_only import _wire, tg  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


# ── P0-1：突破质量 + 量闸（直指 ZEC 那类"追弱突破被回撤"的失血点）──────────────────────────
def test_breakout_quality_failed_waits(judges):
    judges["feats"] = _feats(breakout_quality="failed")   # 已收回的假突破
    r = br.decide(_tframe(LONG_BARS), tick=0.1)
    assert r["outcome"] == "wait" and "突破质量" in r["reason"]


def test_breakout_quality_wick_probe_waits(judges):
    judges["feats"] = _feats(breakout_quality="wick_probe")   # 只有影线试探的弱突破
    r = br.decide(_tframe(LONG_BARS), tick=0.1)
    assert r["outcome"] == "wait" and "突破质量" in r["reason"]


def test_breakout_low_volume_waits(judges, monkeypatch):
    monkeypatch.setattr(br, "volume_state", lambda bars, n=20: {"ratio": 0.5})   # 量比 0.5 < 1.0
    r = br.decide(_tframe(LONG_BARS), tick=0.1)
    assert r["outcome"] == "wait" and "量" in r["reason"]


def test_breakout_good_quality_and_volume_trades(judges):
    judges["feats"] = _feats(breakout_quality="surviving")   # 站稳的真突破；_frame 量比 1.0 达标
    r = br.decide(_tframe(LONG_BARS), tick=0.1)
    assert r["outcome"] == "trade"


# ── P1-2/3：区间有弱趋势只挂顺势腿；纯震荡仍双吃 ─────────────────────────────────────────
def test_weak_always_in_range_drops_counter_leg(pa):
    pa["ai"], pa["ai_reason"] = "AIL", "判定为AIL（近端）"   # 弱 AIL（非强），有上升趋势在推
    r = br.decide_range(_rframe(_rows()), 0.01)
    assert r["outcome"] == "trade" and set(r["plans"]) == {"long"}   # 只挂顺势多腿、不 fade 逆势空腿


def test_clean_range_without_always_in_keeps_both_legs(pa):
    pa["ai"], pa["ai_reason"] = None, ""   # 无 Always-In：纯震荡
    r = br.decide_range(_rframe(_rows()), 0.01)
    assert r["outcome"] == "trade" and set(r["plans"]) == {"long", "short"}   # r3.21 弱偏向双吃保留


# ── P0-2 配套：成交记录没截断时，计划回退仍把仓位判系统（截断判手动在 test_r322）────────────
def test_plan_fallback_counts_system_when_fills_not_exhausted(monkeypatch, tg):
    now = _time.time() * 1000
    rows = [{"instId": BINST, "posSide": "short", "cTime": str(now - 8000e3), "uTime": str(now - 50e3),
             "realizedPnl": "-20", "openAvgPx": "39.0"}]   # 计划对得上、成交记录只 5 条没截断 → 仍系统
    _wire(monkeypatch, tg, rows, [{"posSide": "long", "side": "buy", "tag": "", "ts": str(now - 10e3)}] * 5)
    tg.save_state({"plans": {"p": {"instId": BINST, "posSide": "short", "entry": 39.05}}})
    assert tg.daily_realized_pnl([BINST]) == -20.0


# ── P2-3：SELECTION_FILE 走 env 可覆盖（避免美股时段手动跑 test_us_session 改写线上当日选标）────
def test_selection_file_is_env_overridable():
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    assert 'os.environ.get("PA_SELECTION_FILE")' in src
