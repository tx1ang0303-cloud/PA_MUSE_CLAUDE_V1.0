import itertools
import unittest
from dataclasses import replace

import numpy as np

from entry78_signal import BAR, TTL, Entry, Position, assess, check, resolve
from swing74_entry import Setup
from test_follow73 import feed
from trend70_data import START


def mock(d=1):
    return Setup(
        "A",
        "crypto",
        d,
        "B",
        1,
        START,
        START,
        100 + 2 * d,
        100 - 2 * d,
        2.0,
        0.3,
        5,
        24,
        100.0,
        START,
        100 + 2 * d,
        100 - 2 * d,
        0,
    )


flat = (99.1, 99.8, 99, 99.4)
pop = (99.4, 101.3, 99.3, 101.0)
up = (101.0, 101.5, 100.7, 101.4)
dip = (101.4, 101.45, 100.5, 100.86)
touch = (101.4, 101.45, 99.9, 100.86)
recover = (100.86, 101.85, 100.6, 101.76)
breach = (100.6, 100.7, 99.3, 99.5)
breakout = (101.0, 102.1, 100.7, 102.0)


def tape(before, after=(), d=1):
    bars = [flat] * (16 - len(before)) + list(before) + list(after)
    a = np.array(
        [[START + (i - 16) * BAR, *r, 1] for i, r in enumerate(bars)], dtype=float
    )
    if d < 0:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    return a


def plan(arm, lag=0, d=1, bar=BAR):
    return Position(
        replace(mock(d), t=START + lag * BAR),
        Entry(gate=arm, bar=bar),
        0.01,
        (20, 1, 1, 100),
    )


class EntryTests(unittest.TestCase):
    def test_protocol(self):
        check()

    def test_shallow_symmetry(self):
        for d in (-1, 1):
            ps, obs = assess(mock(d), tape([pop, up, dip, recover], d=d))
            self.assertEqual(set(ps), {"guard", "cancel", "first", "mix"})
            self.assertEqual(obs["initial"], 1)
            self.assertEqual(ps["first"].t, START)
            self.assertEqual(ps["first"].anchor, START - 2 * BAR)

    def test_true_test(self):
        for d in (-1, 1):
            ps, _ = assess(mock(d), tape([pop, up, touch], [recover], d))
            self.assertEqual(ps["test"].t, START + BAR)
            self.assertEqual(ps["first"], ps["test"])
            self.assertEqual(ps["mix"].t, START)

    def test_two_separate_recoveries(self):
        ps, _ = assess(mock(), tape([pop, up, dip, recover], [touch, recover]))
        self.assertEqual(ps["first"].t, START)
        self.assertEqual(ps["second"].t, START + BAR * 2)
        self.assertEqual(ps["test"], ps["second"])

    def test_no_double_count(self):
        ps, _ = assess(mock(), tape([pop, up, dip, touch], [recover, recover]))
        self.assertNotIn("second", ps)

    def test_last_unfinished(self):
        ps, _ = assess(mock(), tape([pop, up, dip, recover, breach]))
        self.assertNotIn("first", ps)
        self.assertNotIn("mix", ps)

    def test_entry_touch_and_stop_touch(self):
        for r in (
            breakout,
            (100.86, 102.0, 100.7, 101.9),
            (100.86, 101.8, 98.0, 101.75),
        ):
            ps, obs = assess(mock(), tape([pop, up, dip], [r, recover]))
            self.assertEqual(obs["reason"], "crossed")
            self.assertNotIn("first", ps)

    def test_gaps_and_inactive(self):
        a = tape([pop, up, dip], [touch, recover])
        a[16, 5] = 0
        for rows in (a, np.delete(a, 16, axis=0)):
            self.assertNotIn("first", assess(mock(), rows)[0])

    def test_older_sequence_reset(self):
        a = tape([pop, up, dip, recover, up, up])
        a[-2, 5] = 0
        ps, _ = assess(mock(), a)
        self.assertEqual(set(ps), {"guard", "cancel"})

    def test_no_lookahead(self):
        rows = tape([pop, up, dip], [recover, touch, recover, breakout])
        data = [assess(mock(), rows[:i])[0] for i in range(16, len(rows) + 1)]
        for earlier, later in itertools.pairwise(data):
            for k, p in earlier.items():
                self.assertEqual(later[k], p)

    def test_no_withdraw_after_trigger(self):
        for d in (-1, 1):
            h = plan("cancel", d=d)
            feed(h, 0, 100, 102.4, 99.1, 99.5)
            self.assertTrue(h.start)
            self.assertFalse(h.tag)

    def test_cancel_pending_only(self):
        for d in (-1, 1):
            for arm in ("guard", "cancel", "first", "mix"):
                h = plan(arm, d=d)
                feed(h, 0, *breach)
                self.assertEqual(h.tag, "withdraw" if arm in ("cancel", "mix") else "")

    def test_quarter_hour_print(self):
        h = plan("cancel", bar=60)
        for i in range(14):
            feed(h, i, *breach)
            self.assertFalse(h.tag)
        feed(h, 14, volume=0)
        self.assertEqual(h.tag, "withdraw")
        h = plan("cancel", bar=60)
        for i in range(15):
            feed(h, i, *breach, volume=0)
        self.assertFalse(h.tag)

    def test_priority_and_delay(self):
        p = mock()
        other = replace(p, score=p.score + 1)
        data = {"A": (tape([pop], [breach]), None)}
        self.assertEqual(resolve([p, other], data, "first", 0, START + TTL), [other])
        self.assertFalse(resolve([p], data, "cancel", BAR, START + TTL))
        self.assertEqual(resolve([p], data, "first", BAR, START + TTL), [p])

    def test_original_expiry(self):
        h = plan("first", lag=31)
        feed(h, 31, *up)
        self.assertEqual(h.tag, "expiry")
        self.assertFalse(resolve([h.p], {}, "first", BAR, START + 2 * TTL))
        ps, _ = assess(mock(), tape([pop, up, dip], [dip] * 31 + [recover]))
        self.assertNotIn("first", ps)
