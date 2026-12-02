"""Regression coverage for the opt-in structural range entry profile."""
import math

import pytest

import brooks_rules as rules
from test_r30_range import _frame, _rows, pa
from test_range_structure_decisions import confirmed


def test_profile_filters_each_native_tier_and_preserves_exit_ladders(pa, monkeypatch):
    frame = _frame(_rows())
    state = confirmed(frame)
    monkeypatch.delenv("PA_ENTRY_PROFILE", raising=False)
    original = rules.decide_range(frame, 0.01, structure=state)
    assert all([p["range_tier"] for p in ps] == ["inner", "edge"] for ps in original["plans"].values())
    assert not any(c["node"] == "range_net_rr" for c in original["checks"])
    monkeypatch.setenv("PA_ENTRY_PROFILE", "  RANGE_NET_RR ")
    result = rules.decide_range(frame, 0.01, structure=state)
    assert result["outcome"] == "trade"
    assert list(result["plans"]) == ["long", "short"]
    for side, (original_inner, original_edge) in original["plans"].items():
        assert result["plans"][side] == [dict(original_edge, entry_profile="range_net_rr")]
        assert original_inner["rr"] >= 1
    checks = [c for c in result["checks"] if c["node"] == "range_net_rr"]
    assert [(c["note"].split("：")[0], c["answer"]) for c in checks] == [
        ("long inner", "否"), ("long edge", "是"), ("short inner", "否"), ("short edge", "是")]
    assert all("净赔率" in c["note"] for c in checks)
    assert "long inner" in result["reason"] and "short inner" in result["reason"]
    monkeypatch.setenv("PA_ENTRY_PROFILE", "default")
    assert rules.decide_range(frame, 0.01, structure=state) == original


def test_rejected_preferred_side_does_not_release_opposite_side(pa, monkeypatch):
    frame = _frame(_rows())
    state = confirmed(frame)
    pa.update(dir="bullish", vb=2.0)
    monkeypatch.delenv("PA_ENTRY_PROFILE", raising=False)
    assert list(rules.decide_range(frame, 0.01, structure=state)["plans"]) == ["long"]
    native_plan = rules._range_plan

    def alter_cost(long, *args, **kwargs):
        plan, reason = native_plan(long, *args, **kwargs)
        if long and plan:
            plan["cost_loss_pct"] = 0.02
        return plan, reason

    monkeypatch.setattr(rules, "_range_plan", alter_cost)
    monkeypatch.setenv("PA_ENTRY_PROFILE", "range_net_rr")
    result = rules.decide_range(frame, 0.01, structure=state)
    assert result["outcome"] == "wait" and result["plans"] == {}
    assert result["range"]["side_pick"]["pick"] is None
    checks = [c for c in result["checks"] if c["node"] == "range_net_rr"]
    assert len(checks) == 2 and all(c["answer"] == "否" and c["note"].startswith("long ") for c in checks)
    assert "净赔率" in result["reason"]


@pytest.mark.parametrize("side,stop,tp", [("long", 126.0, 130.75), ("short", 130.0, 125.25)])
def test_exact_boundary_and_recorded_costs(side, stop, tp):
    # Both net legs are exactly 2.5 in binary floating point.
    plan = dict(entry_price=128.0, stop_loss_price=stop, take_profit_price=tp,
                cost_win_pct=1 / 512, cost_loss_pct=1 / 256, rr=0.1, expectancy_r=-1)
    assert rules.range_plan_meets_net_rr(side, plan)[0]
    plan["take_profit_price"] = math.nextafter(tp, 128.0)
    assert not rules.range_plan_meets_net_rr(side, dict(plan, rr=2.0, expectancy_r=1))[0]
    assert rules.range_plan_meets_net_rr(side, dict(plan, cost_win_pct=0))[0]
    assert rules.range_plan_meets_net_rr(side, dict(plan, cost_loss_pct=0))[0]


@pytest.mark.parametrize("change", [
    {"cost_loss_pct": None}, {"cost_win_pct": float("nan")}, {"cost_loss_pct": -0.01},
    {"entry_price": float("inf")}, {"stop_loss_price": 100}, {"take_profit_price": 99.5}])
def test_invalid_plan_never_qualifies(change):
    plan = dict(entry_price=100, stop_loss_price=99, take_profit_price=104, cost_win_pct=0, cost_loss_pct=0)
    plan.update(change)
    passed, reason = rules.range_plan_meets_net_rr("long", plan)
    assert not passed and reason


def test_profile_waits_for_confirmed_structure_and_keeps_market_context(pa, monkeypatch):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "range_net_rr")
    frame = _frame(_rows())
    for structure in (None, "invalid", dict(confirmed(frame), status="suspended"), dict(confirmed(frame), last_ts=0)):
        result = rules.decide_range(frame, 0.01, structure=structure)
        assert result["outcome"] == "wait" and result["plans"] == {}
        assert result["volume"] is not None
