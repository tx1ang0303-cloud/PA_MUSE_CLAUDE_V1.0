"""2026-11-30 r3.15 审查修复回归用例（所有 OKX 调用都打桩）：
- P0-1 状态文件原子写：trade_guard.save_state / bridge._write_state_atomic 在 os.replace 失败（模拟写一半被杀）
  时，线上 trade_state.json 仍是旧内容，不会被写成半个 JSON 让 load_state 读成 {}、把持仓记录清空；
- P0-2 区间反手按本地认领时戳 at 选「先开的那腿」：交易所 cTime 被部分成交 / 加仓刷新时也不认错腿；
- P0-3 平仓记录一屏（100 条）装不下当日 / 最近 2h 时按「查不到」保守返回 None（熔断停新仓 / 暂停该标的）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import auto_trade_cycle as cycle
from test_r30_range import INST, SUN, _state, _st, _log, ex, rsb  # noqa: F401  （ex / rsb 是 fixture）
from test_r322_breaker_system_only import tg, _wire  # noqa: F401  （tg 是 fixture）

ROOT = Path(__file__).resolve().parents[1]


def _boom(*a, **k):
    raise OSError("replace 失败（模拟崩溃）")


# ── P0-1 原子写 ─────────────────────────────────────────────────────────────────

def test_save_state_atomic_keeps_old_file_on_replace_failure(tg, monkeypatch):
    tg.save_state({"positions": {"SOXL|long": {"sl": 1.0}}})
    assert tg.load_state() == {"positions": {"SOXL|long": {"sl": 1.0}}}
    monkeypatch.setattr(tg.os, "replace", _boom)                 # 改名那一刻崩
    with pytest.raises(OSError):
        tg.save_state({"positions": {"SOXL|long": {"sl": 2.0}}})
    assert tg.load_state() == {"positions": {"SOXL|long": {"sl": 1.0}}}   # 线上文件仍是旧内容、没被写坏


def test_bridge_write_state_atomic_keeps_old_file_on_replace_failure(tmp_path, monkeypatch):
    import pa_agent_bridge_live_soxl as bridge
    sf = tmp_path / "trade_state.json"
    monkeypatch.setattr(bridge, "STATE_FILE", sf)
    bridge._write_state_atomic({"plans": {"a": 1}})
    assert json.loads(sf.read_text(encoding="utf-8")) == {"plans": {"a": 1}}
    monkeypatch.setattr(bridge.os, "replace", _boom)
    with pytest.raises(OSError):
        bridge._write_state_atomic({"plans": {"b": 2}})
    assert json.loads(sf.read_text(encoding="utf-8")) == {"plans": {"a": 1}}   # 没被写成半个


# ── P0-2 区间反手按本地认领时戳选先开腿 ──────────────────────────────────────────────

def test_reversal_uses_claim_time_not_refreshed_ctime(rsb, ex):
    # 多先成交（at 更早）、空后成交；但交易所 cTime 被加仓 / 部分成交刷新成「空看起来更早」。
    # 必须按本地认领时戳 at 平先开的多单——旧代码信 cTime 会把刚成交的空单误平、留多单逆势裸奔。
    _state({}, {"long": {"at": SUN - 3600, "entry": 38.05}, "short": {"at": SUN - 60, "entry": 38.39}})
    ex["pos"] = [{"posSide": "long", "pos": 0.33, "margin": 12.5, "cTime": 2000.0},    # cTime 被刷新成更晚
                 {"posSide": "short", "pos": 0.33, "margin": 12.5, "cTime": 1000.0}]   # cTime 看似更早
    cycle.manage_range_orders(now=SUN)
    assert ex["closed"] == ["long"] and list(_st()["filled"]) == ["short"]
    assert "cTime 判定的先开腿不一致" in _log(rsb)


# ── P0-3 平仓记录一屏装不下时保守返回 None ────────────────────────────────────────────

def test_daily_pnl_none_when_today_closes_exceed_one_screen(monkeypatch, tg):
    now = time.time() * 1000
    rows = [{"instId": INST, "posSide": "long", "cTime": str(now - 3600e3),
             "uTime": str(now - 60e3), "realizedPnl": "-1"} for _ in range(100)]   # 取满一屏、全在今天
    _wire(monkeypatch, tg, rows, [])
    assert tg.daily_realized_pnl([INST]) is None                       # 当日平仓笔数 >100：算不全 → 保守
    assert tg.breaker_status([INST], lambda m: None) == "unknown"      # → 熔断本轮不开新仓


def test_daily_pnl_ok_when_one_screen_reaches_back_before_today(monkeypatch, tg):
    now = time.time() * 1000
    rows = [{"instId": INST, "posSide": "long", "cTime": str(now - 3600e3),
             "uTime": str(now - 60e3), "realizedPnl": "-1"} for _ in range(99)]
    rows.append({"instId": INST, "posSide": "long", "cTime": str(now - 90000e3),
                 "uTime": str(now - 90000e3), "realizedPnl": "-9"})     # 最旧一条在约 25h 前（今天之前）
    _wire(monkeypatch, tg, rows, [])
    assert tg.daily_realized_pnl([INST]) is not None                   # 窗口已覆盖到今天开头，不算截断


def test_recent_losing_closes_none_when_two_hours_exceed_one_screen(monkeypatch, tg):
    now = time.time() * 1000
    rows = [{"instId": INST, "posSide": "long", "uTime": str(now - 60e3), "realizedPnl": "-1"}
            for _ in range(100)]                                       # 最近 2h 取满一屏
    _wire(monkeypatch, tg, rows, [])
    assert tg.recent_losing_closes(INST) is None                       # 看不全 → 保守暂停该标的开新仓
