"""r3.25 额度抢占（撤旧换新），r3.26（#5，GPT 执行审查）修正后的语义：
更优/更新的新区间信号被"额度不够"挡住时，撤掉别的标的上挂着没成交、挂够久的旧区间单腾额度。
主判据 = 挂得久（≥ MIN_AGE，避 churn/竞态）+ 额度在挤；期望只作护栏（旧单明显更优才保护不撤，GAP=0 即
新单不差于旧单就可换）；拿不到期望的旧单按"挂得久"处理可撤。挂得最久的先撤、同龄期望低的先撤、腾够就停。
（原 r3.25 要求期望差 ≥0.30R 在数学上不可达=死功能，且测试用了引擎造不出的 0.50R 给了假绿，这里一并修正。）
所有 OKX 调用都打桩，绝不触碰真实交易所。"""
from __future__ import annotations

import pytest

import auto_trade_cycle as cycle

A = "TRUMP-USDT-SWAP"   # 新信号的标的（要腾额度给它）
B = "ZEC-USDT-SWAP"     # 别的标的，挂着没成交的旧区间单
C = "UNI-USDT-SWAP"

NOW = 1_000_000.0


@pytest.fixture
def pre(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_RANGE_MODE", "fixed60")   # 本组回归验证既有固定窗口订单与对账路径
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "total_margin", lambda: 250.0)
    monkeypatch.setattr(cycle, "_trigger_reserved_margin", lambda: 0.0)
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: True)
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)   # 撤前没成交
    monkeypatch.setattr(cycle, "_order_state", lambda inst, oid: "canceled")   # 终态，正常移除
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_ENABLED", True)
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_MIN_AGE_MIN", 10)
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_MIN_EXP_GAP", 0.0)
    return tmp_path


def _order(oid, margin, exp, age_min):
    return {"ord_id": oid, "tier": "inner", "px": 1.0, "sl": 0.9, "tp1": 1.1,
            "margin": margin, "exp": exp, "placed": NOW - age_min * 60}


def _state_with_B(order):
    return {B: {"symbol": "ZEC", "inst": B, "orders": {"long": [order]}, "filled": {}}}


def test_preempts_stale_order(pre):
    # 额度 250、B 旧单预留 100 → 剩 150；A 要 200 → 缺 50。B 挂 20 分钟、期望 0.1 不比新单(0.15)优 → 被撤。
    state = _state_with_B(_order("b1", 100.0, 0.1, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == pytest.approx(100.0)
    assert B not in state


def test_keeps_fresh_order(pre):
    # 主判据：只挂了 2 分钟（< 10）→ 不撤，避免 churn / 竞态。
    state = _state_with_B(_order("b1", 100.0, 0.1, 2))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == 0.0 and state[B]["orders"]["long"]


def test_protects_clearly_better_order(pre):
    # 期望护栏：B 期望 0.20 比新单 0.10 明显更优（> 0.10 + GAP 0）→ 即便挂得久也保护不撤。
    state = _state_with_B(_order("b1", 100.0, 0.20, 30))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.10, state=state, now=NOW)
    assert freed == 0.0 and state[B]["orders"]["long"]


def test_preempts_unknown_exp_when_stale(pre):
    # 拿不到期望（旧状态升级，exp=None）：按"挂得久"处理，可撤（不再一律保护）。
    state = _state_with_B(_order("b1", 100.0, None, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == pytest.approx(100.0) and B not in state


def test_no_preempt_when_quota_free(pre):
    # B 只预留 20 → 剩 230 ≥ 200：额度够，不动任何单。
    state = _state_with_B(_order("b1", 20.0, 0.1, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == 0.0 and state[B]["orders"]["long"]


def test_skips_filled_side(pre):
    # B 的 long 已成交（边缘档在给已成交仓加码）：这一档不撤。
    state = _state_with_B(_order("b1", 100.0, 0.1, 20))
    state[B]["filled"] = {"long": {"at": NOW - 1200}}
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == 0.0 and state[B]["orders"]["long"]


def test_oldest_first_and_stops_when_enough(pre):
    # 两张都合格、只需腾 50：挂得最久的先撤，够了就停。
    state = {
        B: {"symbol": "ZEC", "inst": B, "orders": {"long": [_order("b1", 60.0, 0.1, 15)]}, "filled": {}},
        C: {"symbol": "UNI", "inst": C, "orders": {"long": [_order("c1", 60.0, 0.1, 40)]}, "filled": {}},
    }
    # 额度 250 − 预留 120 = 130；A 要 180 → 缺 50。C 挂 40 分钟比 B 15 分钟久 → 先撤 C。
    freed = cycle._preempt_quota_for(A, needed=180.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == pytest.approx(60.0)
    assert C not in state and state[B]["orders"]["long"]


def test_logs_candidate_for_instrumentation(pre):
    # 埋点：抢占时日志记下每对新旧候选（期望 / 挂单时长 / 保证金），供后续用真实数据定门槛。
    state = _state_with_B(_order("b1", 100.0, 0.1, 20))
    cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    log = (pre / "auto_trade.log").read_text(encoding="utf-8")
    assert "额度抢占候选" in log and "保证金" in log


def test_disabled_switch(pre, monkeypatch):
    monkeypatch.setattr(cycle, "QUOTA_PREEMPT_ENABLED", False)
    state = _state_with_B(_order("b1", 100.0, 0.1, 20))
    freed = cycle._preempt_quota_for(A, needed=200.0, best_e_new=0.15, state=state, now=NOW)
    assert freed == 0.0 and state[B]["orders"]["long"]
