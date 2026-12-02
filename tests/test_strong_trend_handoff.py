"""Opt-in §2.4 strength labels; bars and indicators use production's K1-first order."""
from types import SimpleNamespace

import pytest

from pa_agent.ai import decision_nodes as dn


# Chronological closes. The recent trend resumes after two rising swing
# highs/lows, though most of the structural pivots lie outside the last 8 bars.
CLOSES = (100,101,105,103,100,98,100,105,108,106,104,102,104,106,110,109,111,112,114,116)


def make_frame(chronological=CLOSES, *, long=True, atr=2.0):
    def signed(px):
        return px if long else 250-px

    count = len(chronological)
    bars = tuple(
        SimpleNamespace(seq=count-i, close=signed(px), high=signed(px)+0.2, low=signed(px)-0.2)
        for i, px in reversed(list(enumerate(chronological)))
    )
    ema = tuple(signed(80+0.5*i) for i in reversed(range(count)))
    return SimpleNamespace(bars=bars, indicators=SimpleNamespace(ema20=ema, atr14=(atr,)*count))


@pytest.mark.parametrize("long,branch", [(True, "AIL"), (False, "AIS")])
def test_structural_preserves_direction_and_measures_only_adverse_moves(long, branch):
    frame = make_frame(long=long)
    default = dn.judge_always_in(frame)
    assert default == dn.judge_always_in(frame, strength_mode="legacy")
    structural = dn.judge_always_in(frame, strength_mode="structural")
    assert default.branch == structural.branch == branch
    assert default.answer == structural.answer
    assert f"弱{branch}" in default.reason
    assert f"强{branch}" in structural.reason
    assert "结构K20-K1" in structural.reason
    assert "最大逆向收盘回撤0.50×ATR" in structural.reason
    assert "最大价格区间6.00×ATR" in default.reason


@pytest.mark.parametrize("long,branch", [(True, "AIL"), (False, "AIS")])
def test_adverse_close_depth_is_inclusive_at_1_5_atr(long, branch):
    closes = list(CLOSES)
    for counter_move, expected in ((3.0, "强"), (3.01, "弱")):
        closes[15] = closes[14] - counter_move
        result = dn.judge_always_in(make_frame(closes, long=long), strength_mode="structural")
        assert result.branch == branch
        assert f"{expected}{branch}" in result.reason


@pytest.mark.parametrize("atr", [0.0, float("nan"), float("inf")])
def test_missing_atr_never_grants_structural_strength(atr):
    frame = make_frame(atr=atr)
    assert "强AIL" not in dn.judge_always_in(frame, strength_mode="structural").reason


def test_direction_with_no_confirmed_swings_remains_weak():
    frame = make_frame(range(100,120))
    result = dn.judge_always_in(frame, strength_mode="structural")
    assert result.branch == "AIL" and "弱AIL" in result.reason
    assert "枢轴不足" in result.reason


def test_extremes_outside_structure_window_cannot_change_label():
    frame = make_frame()
    older = [SimpleNamespace(seq=i, close=75, high=5000, low=-5000) for i in range(21, 41)]
    longer = SimpleNamespace(bars=frame.bars+tuple(older), indicators=frame.indicators)
    assert (dn.judge_always_in(frame, strength_mode="structural")
            == dn.judge_always_in(longer, strength_mode="structural"))


def test_unknown_mode_fails_instead_of_silently_using_a_different_rule():
    with pytest.raises(ValueError, match="strength mode"):
        dn.judge_always_in(make_frame(), strength_mode="typo")
