"""2026-11-29 审查：交易者方程扣往返成本；提示词里的数字与代码常量保持一致。"""
from __future__ import annotations

import pytest

import auto_trade_cycle as cycle
from pa_agent.ai.decision_stance import build_decision_stance_guidance
from pa_agent.util import trade_metrics as tm

STANCES = ("conservative", "balanced", "aggressive", "extreme_aggressive")


def _plan(entry, stop, tp1, win):
    return {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": entry,
        "stop_loss_price": stop,
        "take_profit_price": tp1,
        "take_profit_price_2": tp1 + (tp1 - entry),
        "estimated_win_rate": win,
    }


def _equation_errors(decision):
    errors = tm.validate_order_trade_metrics(decision, apply_rr_cap_adjustment=False)
    return [e for e in errors if "trader equation" in e]


def test_gross_equation_unchanged_without_env(monkeypatch):
    monkeypatch.delenv(tm.EQUATION_COSTS_ENV, raising=False)
    assert tm.passes_trader_equation(55, risk=1.0, reward=1.0)
    assert not tm.passes_trader_equation(50, risk=1.0, reward=1.0)
    assert not _equation_errors(_plan(100.0, 99.7, 100.3, 55))


def test_costs_reject_tight_one_to_one(monkeypatch):
    # 止损 0.3%、1:1、胜率 55%：盈利成本 0.05% ≈ 0.17R、亏损成本 0.09% ≈ 0.3R，扣费后期望约 −0.13R（r2.4）
    monkeypatch.setenv(tm.EQUATION_COSTS_ENV, "1")
    errors = _equation_errors(_plan(100.0, 99.7, 100.3, 55))
    assert errors and "round-trip cost" in errors[0]


def test_costs_keep_two_to_one_with_room(monkeypatch):
    # 止损 0.5%、2:1、胜率 50%：成本 0.2R，扣费后期望约 +0.3R，仍应通过
    monkeypatch.setenv(tm.EQUATION_COSTS_ENV, "1")
    assert not _equation_errors(_plan(100.0, 99.5, 101.0, 50))


def test_reward_smaller_than_cost_never_passes():
    assert not tm.passes_trader_equation(90, risk=1.0, reward=0.05, cost=0.1)


def test_round_trip_cost_handles_bad_input():
    assert tm.round_trip_cost(None) == 0.0
    assert tm.round_trip_cost("abc") == 0.0
    assert tm.round_trip_cost(-5) == 0.0
    assert tm.round_trip_cost(200.0) == pytest.approx(200.0 * tm.ROUND_TRIP_COST_PCT)


@pytest.mark.parametrize("stance", STANCES)
def test_prompt_numbers_match_code(stance):
    text = build_decision_stance_guidance(stance)
    assert "trade_confidence 统一标尺" in text
    assert f"RR>{tm.MAX_TP1_RISK_REWARD_RATIO:.1f}" in text
    assert f"入场价×{tm.COST_WIN_PCT:.2%}" in text and f"入场价×{tm.COST_LOSS_PCT:.2%}" in text
    assert f"入场价的 {cycle.MIN_RISK_PCT:.1%}" in text
