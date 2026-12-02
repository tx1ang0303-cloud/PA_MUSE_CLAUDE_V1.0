"""Verify that both detectors share pricing and the production market filters."""
import pytest

import brooks_rules as rules
from test_r30_range import _frame, _rows, pa


def confirmed(frame):
    return {"id": "box-1", "status": "confirmed", "last_ts": frame.bars[0].ts_open,
            "low": 99.0, "high": 101.0, "touches_low": 2, "touches_high": 2, "crossings": 3}


def test_structure_and_fixed_use_same_pricing(pa):
    frame = _frame(_rows())
    fixed = rules.decide_range(frame, 0.01)
    dynamic = rules.decide_range(frame, 0.01, structure=confirmed(frame))
    assert fixed["outcome"] == dynamic["outcome"] == "trade"
    assert fixed["plans"] == dynamic["plans"]
    assert dynamic["range"]["structure_id"] == "box-1"


def test_confirmed_box_need_not_span_sixty_bars(pa):
    frame = _frame(_rows(blocks=1))
    assert len(frame.bars) < rules.RANGE_LOOKBACK
    assert rules.decide_range(frame, 0.01)["outcome"] == "wait"
    state = confirmed(frame)
    assert rules.decide_range(frame, 0.01, structure=state)["outcome"] == "trade"
    pa["barbwire"] = True
    assert not rules.decide_range(frame, 0.01, structure=state)["plans"]


@pytest.mark.parametrize("changes", [{"status": "suspended"}, {"status": "invalidated"},
                                     {"last_ts": 0}, {"id": None}, {"low": float("nan")},
                                     {"high": 99.5}, {"touches_low": 1}])
def test_waiting_invalid_or_stale_box_never_prices_an_order(pa, changes):
    frame = _frame(_rows())
    state = {**confirmed(frame), **changes}
    result = rules.decide_range(frame, 0.01, structure=state)
    assert result["outcome"] == "wait" and not result["plans"]