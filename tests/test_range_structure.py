"""Behavioral checks for the causal, persistent price-range detector."""
import json
import unittest
from types import SimpleNamespace

from range_structure import update_structure


START = 1_800_000_000_000
FIVE_MIN = 300_000
TICK = 0.01


def bars(closes, *, start=START, opening=100.0):
    candles = []
    for index, close in enumerate(closes):
        candles.append(SimpleNamespace(
            ts_open=start + index * FIVE_MIN, open=opening, close=close,
            high=max(opening, close) + (0.1 if close >= opening else 0.025),
            low=min(opening, close) - (0.1 if close <= opening else 0.025),
            closed=True,
        ))
        opening = close
    return candles


def following(previous, closes):
    return bars(closes, start=previous[-1].ts_open + FIVE_MIN, opening=previous[-1].close)


def box():
    # Traverse both edges repeatedly; the whole history fits into 32 bars.
    path = [102, 104, 102, 100, 98, 96, 98, 100]
    return bars(path * 4)


def update(state, candles):
    return update_structure(state, candles, tick=TICK)


def identity(state):
    return state["id"], state["low"], state["high"]


class TestRangeStructure(unittest.TestCase):
    def test_opposing_reversals_confirm_without_waiting_for_sixty_bars(self):
        candles = box()
        state = update(None, candles)
        assert len(candles) < 60
        assert state["status"] == "confirmed"
        assert state["id"]
        self.assertAlmostEqual(state["low"], 95.9)
        self.assertAlmostEqual(state["high"], 104.1)
        assert state["touches_high"] >= 2 and state["touches_low"] >= 2
        assert state["crossings"] >= 2

    def test_neighboring_upper_wicks_do_not_count_as_independent_retests(self):
        candles = box()
        approach = following(candles, [102, 104, 103.75, 103.8])
        clustered = following(approach, [103.75, 103.8] * 6)
        for candle in clustered:
            candle.high = 104.1
        first = update(None, candles + approach)
        touches, crossings = first["touches_high"], first["crossings"]
        after = update(first, clustered)
        assert after["status"] == "confirmed"
        assert after["touches_high"] == touches
        assert after["crossings"] == crossings

    def test_confirmed_edges_and_id_survive_sixty_bars_in_the_middle(self):
        candles = box()
        original = update(None, candles)
        boundary = identity(original)
        quiet = following(candles, [100.15, 99.85] * 40)
        after = update(original, quiet)
        assert after["status"] == "confirmed"
        assert identity(after) == boundary
        assert after["last_ts"] == quiet[-1].ts_open

    def test_candidate_can_finish_both_retests_over_320_bars_after_the_first(self):
        first_turns = bars([102, 104, 102, 100, 98, 96, 98, 100])
        seeded = update(None, first_turns)
        self.assertEqual((seeded["status"], seeded["touches_high"], seeded["touches_low"]),
                         ("candidate", 1, 1))
        boundary = identity(seeded)
        # A slow drift within the box creates neither new edge tests nor
        # the independent interior swings that would seed a smaller candidate.
        inside = following(first_turns, [100 + i / 1000 for i in range(1, 342)])
        partial = update(seeded, inside[:173])
        restored = json.loads(json.dumps(partial, allow_nan=False))
        pending = update(restored, inside[173:])
        self.assertEqual(identity(pending), boundary)
        self.assertEqual((pending["status"], pending["touches_high"], pending["touches_low"]),
                         ("candidate", 1, 1))
        retests = following(inside, [102, 104, 102, 100, 98, 96, 98])
        first_retest = update(pending, retests[:3])
        self.assertEqual((first_retest["status"], first_retest["touches_high"], first_retest["touches_low"]),
                         ("candidate", 2, 1))
        confirmed = update(first_retest, retests[3:])
        self.assertEqual((confirmed["status"], confirmed["touches_high"], confirmed["touches_low"]),
                         ("confirmed", 2, 2))
        self.assertEqual(identity(confirmed), boundary)
        self.assertEqual(confirmed, update(None, first_turns + inside + retests))

    def test_confirmed_box_stays_active_after_512_more_bars_and_a_restart(self):
        original_bars = box()
        state = update(None, original_bars)
        boundary = identity(state)
        interior = following(original_bars, [100.15, 99.85] * 256)
        for index, candle in enumerate(interior):
            if index == 300:
                state = json.loads(json.dumps(state, allow_nan=False))
            state = update(state, [candle])
            self.assertEqual(state["status"], "confirmed")
            self.assertEqual(identity(state), boundary)
        self.assertEqual(state, update(None, original_bars + interior))

    def test_outside_wick_with_an_inside_close_keeps_confirmed_edges(self):
        candles = box()
        original = update(None, candles)
        boundary = identity(original)
        spike = following(candles, [100.1])[0]
        spike.high = 110.0
        after = update(original, [spike])
        assert after["status"] == "confirmed"
        assert identity(after) == boundary

    def test_close_outside_suspends_and_prompt_return_restores_same_box(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                candles = box()
                original = update(None, candles)
                boundary = identity(original)
                excursion = following(candles, [100 + sign * 5.5, 100 + sign * 2])
                pending = update(original, excursion[:1])
                assert pending["status"] == "suspended"
                assert identity(pending) == boundary
                restored = update(pending, excursion[1:])
                assert restored["status"] == "confirmed"
                assert identity(restored) == boundary

    def test_breakout_with_follow_through_invalidates_the_old_box(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                candles = box()
                initial = update(None, candles)
                outside = following(candles, [100 + sign * v for v in (5.5, 7.5, 9.5, 11.5)])
                state = initial
                states = []
                for candle in outside:
                    state = update(state, [candle])
                    states.append(state["status"])
                assert states[0] == "suspended"
                assert "invalidated" in states
                assert state["status"] != "confirmed"

    def test_a_directional_staircase_does_not_become_a_box(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                path = [100 + sign * (4 * i + offset) for i in range(10) for offset in (1.5, 3, 2, 4)]
                candles = bars(path)
                state = None
                for candle in candles:
                    state = update(state, [candle])
                    assert state["status"] != "confirmed"

    def test_stream_replay_and_persisted_overlapping_batches_match(self):
        candles = box()
        candles += following(candles, [102, 105.5, 102, 100, 98])
        expected = update(None, candles)
        stream = None
        for candle in candles:
            stream = update(stream, [candle])
        assert stream == expected
        partial = update(None, candles[:23])
        restored = json.loads(json.dumps(partial, allow_nan=False))
        replayed = update(restored, candles[16:])
        assert replayed == expected
        assert update(replayed, candles) == expected

    def test_open_bar_has_no_effect_until_it_closes(self):
        candles = box()
        original = update(None, candles)
        snapshot = json.loads(json.dumps(original, allow_nan=False))
        unfinished = following(candles, [112])[0]
        unfinished.closed = False
        assert update(original, [unfinished]) == snapshot
        assert update(None, candles + [unfinished]) == original
        unfinished.closed = True
        assert update(original, [unfinished])["status"] == "suspended"
