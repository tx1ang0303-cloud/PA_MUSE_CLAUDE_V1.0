"""r3.25 额度抢占（撤旧换新）：更优的新区间信号被"额度不够"挡住时，撤掉别的标的上期望更低、挂够久、
记录了期望的旧区间单腾额度。三重保守闸（挂够久、期望差 ≥ gap、无 exp 不撤）；只动区间挂单。
所有 OKX 调用（撤单 / 查成交）都打桩，绝不触碰真实交易所或实盘状态。"""
from __future__ import annotations

import pytest

import auto_trade_cycle as cycle

A = "TRUMP-USDT-SWAP"   # 新信号的标的（要腾额度给它）
B = "ZEC-USDT-SWAP"     # 别的标的，挂着没成交的旧区间单
C = "UNI-USDT-SWAP"


@pytest.fixture
def pre(monkeypatch, tmp_path):
    """把额度、触发预留、撤单、查成交、日志都打桩成确定值；撤单一律成功、查成交为 0（即没成交、纯撤单）。"""
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "total_margin", lambda: 250.0)
    monkeypatch.setattr(cycle, "_trigger_reserved_margin", lambda: 0.0)
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: True)
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)   # 撤前没成交
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_ENABLED", True)
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_MIN_AGE_MIN", 10)
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_MIN_EXP_GAP", 0.3)
    return tmp_path


NOW = 1_000_000.0


def _order(oid, margin, exp, age_min):
    return {"ord_id": oid, "tier": "inner", "px": 1.0, "sl": 0.9, "tp1": 1.1,
            "margin": margin, "exp": exp, "placed": NOW - age_min * 60}


def _state_with_B(order):
    return {B: {"symbol": "ZEC", "inst": B, "orders": {"long": [order]}, "filled": {}}}


def test_preempts_lower_exp_stale_order(pre):
    # 额度 250、B 旧单预留 100 → 剩 150；A 新单要 200、期望 0.5 → 缺 50。B 期望 0.0、挂 20 分钟 → 被撤。
    state = _state_with_B(_order("b1", 100.0, 0.0, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == pytest.approx(100.0)
    assert B not in state   # 撤空后该标的从状态里移除


def test_keeps_fresh_order(pre):
    # 同样场景，但 B 的单只挂了 2 分钟（< 10 分钟）：不撤，避免 churn / 竞态。
    state = _state_with_B(_order("b1", 100.0, 0.0, 2))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == 0.0
    assert state[B]["orders"]["long"]   # 旧单还在


def test_keeps_higher_exp_order(pre):
    # B 期望 0.4，新信号 0.5：差 0.1 < gap 0.3，不值得换，不撤。
    state = _state_with_B(_order("b1", 100.0, 0.4, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == 0.0
    assert state[B]["orders"]["long"]


def test_keeps_order_without_exp(pre):
    # 旧状态升级、拿不到期望（exp=None）：一律保护不撤。
    o = _order("b1", 100.0, None, 20)
    state = _state_with_B(o)
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == 0.0
    assert state[B]["orders"]["long"]


def test_no_preempt_when_quota_free(pre):
    # B 只预留 20 → 剩 230 ≥ 新单要的 200：额度够，不动任何单。
    state = _state_with_B(_order("b1", 20.0, 0.0, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == 0.0
    assert state[B]["orders"]["long"]


def test_skips_filled_side(pre):
    # B 的 long 方向已成交（边缘档在给已成交仓加码）：这一档不撤。
    state = _state_with_B(_order("b1", 100.0, 0.0, 20))
    state[B]["filled"] = {"long": {"at": NOW - 1200}}
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == 0.0
    assert state[B]["orders"]["long"]


def test_cancels_lowest_exp_first_and_stops_when_enough(pre):
    # 三张可撤旧单，只需腾 50：先撤期望最低的那张（够了就停，不多撤）。
    state = {
        B: {"symbol": "ZEC", "inst": B, "orders": {"long": [_order("b1", 60.0, 0.1, 20)]}, "filled": {}},
        C: {"symbol": "UNI", "inst": C, "orders": {"long": [_order("c1", 60.0, -0.2, 20)]}, "filled": {}},
    }
    # 额度 250 − 预留 120 = 130；新单要 180、期望 0.5 → 缺 50。两张都合格（exp ≤ 0.2），先撤最低的 C。
    freed = cycle._preempt_quota_for(A, needed=180.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == pytest.approx(60.0)
    assert C not in state          # 期望最低的 C 被撤
    assert state[B]["orders"]["long"]   # 够了就停，B 保留


def test_disabled_switch(pre, monkeypatch):
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_ENABLED", False)
    state = _state_with_B(_order("b1", 100.0, 0.0, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.5, state=state, now=NOW)
    assert freed == 0.0
    assert state[B]["orders"]["long"]
