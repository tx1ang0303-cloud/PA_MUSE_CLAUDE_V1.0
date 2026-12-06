"""Offline 5m edge exits. No exchange or order execution."""
import pytest

from research.range_mtf_journal import _protected_mark


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("ranges,reason,move", [
    ([(-1, 11, 2)], "time", 2),  # entry-second high may precede entry
    ([(-1, 1, 0), (0, 9, 7)], "time", 7),  # target touched only
    ([(-1, 1, 0), (0, 10, 7)], "target", 9),
    ([(-1, 1, 0), (-4, 10, 7)], "stop", -4),
    ([(-2, 11, 0)], "stop", -2),
    ([(-1, 1, 0), (-12, -7, -9)], "stop", -12),
])
def test_edge_exits(side, ranges, reason, move):
    entry = 10_000
    def price(k):
        return (entry + k * side) / 10
    name, other = ("long", "short") if side == 1 else ("short", "long")
    obs = {"tick_size": "0.1", "sides": {name: {"edge": price(-1)}, other: {"edge": price(10)}}}
    window = []
    for i, (lo, hi, c) in enumerate(ranges):
        a, b = sorted((price(lo), price(hi)))
        window.append([i * 1000, price(c), b, a, price(c), 1])
    mark = _protected_mark(obs, side, entry, window)
    assert mark["exit_reason"] == reason
    assert mark["stop_ticks"] == entry - side * 2
    assert mark["target_ticks"] == entry + side * 9
    assert mark["after_10bp"] == move - 10
    assert mark["after_7bp"] == move - 7


@pytest.mark.parametrize("opposite", [{}, {"edge": 101}, {"edge": 99}])
def test_no_forward_inference_of_absent_or_nonprofitable_target(opposite):
    obs = {"tick_size": "1", "sides": {"long": {"edge": 99}, "short": opposite}}
    assert _protected_mark(obs, 1, 100, []) == {"exit_reason": "invalid_geometry"}
