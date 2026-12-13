"""Regressions for four shared constraints, pivot timing, trailing stops and diagnostic limits."""

import unittest
from types import SimpleNamespace

import numpy as np

from swing87_earlier import Earlier, check
from swing87_engine import Journal, Pivot, Swing, allowed, policy
from swing87_range import path
from wave71_rank import DAY

T = DAY * 20000


def px(n, o, h, l, c, d=1, v=1):
    if d < 0:
        o, h, l, c = 200 - o, 200 - l, 200 - h, 200 - c
    return np.array([T + n * 900, o, h, l, c, v], dtype=float)


def plan(s="A", d=1, score=1):
    return SimpleNamespace(
        s=s,
        t=T,
        score=score,
        side=d,
        entry=100,
        stop=100 - 10 * d,
        level=100 - d,
        ttl=28800,
        source="parent",
        flag=False,
    )


def run(mode="swing", d=1, end=117, before=1, cls=Swing):
    p = plan(d=d)
    rule = policy(mode, [p], {})
    h = cls(p, rule, 0.1, (2, 2, 1, 100))
    for i, (o, top, lo, c) in enumerate(
        [
            (100, 103, 99, 102),
            (103, 115, 109, 113),
            (112, 113, 107, 108),
            (108, max(end, 116), 105, end),
        ]
    ):
        if i == 1:
            o = 110
        h.step(T + 900 * i, px(i, o, top, lo, c, d, v=before if i == 2 else 1), 0)
    return h


class TestProtection(unittest.TestCase):
    def test_frozen(self):
        check()

    def test_low_between_two_highs(self):
        p = Pivot()
        self.assertIsNone(p.update(1, 11, 9, 10))
        self.assertIsNone(p.update(2, 10, 8, 9))
        self.assertEqual(p.update(3, 15, 5, 14), (1, 2, 8))
        self.assertIsNone(p.update(4, 16, 6, 16))

    def test_wick_is_distinct(self):
        for wick in (True, False):
            p = Pivot(wick)
            p.update(1, 13, 10, 12)
            p.update(2, 12, 9, 11)
            self.assertEqual(bool(p.update(3, 14, 8, 13)), wick)

    def test_no_pullback_no_raise(self):
        p = Pivot()
        p.update(1, 10, 6, 9)
        p.update(2, 10, 7, 9)
        self.assertIsNone(p.update(3, 11, 8, 11))

    def test_tied_high(self):
        p = Pivot()
        p.update(1, 10, 6, 9)
        self.assertIsNone(p.update(2, 10, 5, 10))
        self.assertEqual(p.update(3, 12, 7, 12), (1, 2, 5))

    def test_mirror_and_next_bar(self):
        for d in (1, -1):
            h = run(d=d)
            self.assertEqual(h.stop, 100 + d * 6.9)
            self.assertFalse(h.tag)
            self.assertEqual(h.moves[0][:3], [T + 3600, T + 1800, T + 2700])
            h.step(T + 3600, px(4, 112, 113, 105, 108, d), 0)
            self.assertEqual(h.tag, "protected")
            self.assertAlmostEqual(h.x, h.stop)
            self.assertGreater(h.cash, 0)

    def test_gap_not_guaranteed(self):
        h = run()
        h.step(T + 3600, px(4, 99, 108, 98, 100), 0)
        self.assertEqual(h.tag, "gap_stop")
        self.assertLess(h.cash, 0)

    def test_reset_across_dry_bar(self):
        self.assertFalse(run(before=0).moves)

    def test_break_without_close(self):
        self.assertFalse(run(end=114).moves)
        self.assertTrue(run(mode="wick", end=114).moves)

    def test_first_and_tail(self):
        self.assertTrue(run("first").moves)
        self.assertFalse(run("tail").moves)
        self.assertTrue(run("tail", end=121).moves)
        self.assertFalse(run("first", end=121).moves)
        self.assertFalse(run("wick", end=121, cls=Earlier).moves)

    def test_hour_waits(self):
        self.assertFalse(run("hour").moves)

    def test_other_receipts(self):
        for kind in ("permit", "gated"):
            for v in ("held", "full", "priority", "paused", "delayed", "budget"):
                self.assertFalse(allowed(kind, v))
            self.assertTrue(allowed(kind, "pending"))
        self.assertTrue(allowed("queue", "held"))
        self.assertTrue(allowed("busy", "priority"))
        self.assertFalse(allowed("busy", "held"))
        self.assertFalse(allowed("queue", "full"))

    def test_priority_strict(self):
        plans = [plan(s=x, score=2) for x in "ABCDEF"]
        info = {"lotSz": "0.01", "minSz": "0.01", "tickSz": "0.1", "ctVal": "0.1"}
        book = Journal(dict.fromkeys("ABCDEFG", info), policy("clock", plans, {}))
        for p in plans:
            book.admit(p)
        self.assertEqual(book.decisions["F", T]["verdict"], "priority")
        self.assertEqual(len(book.live), 5)
        book.admit(plan(s="G", score=3))
        self.assertEqual(book.decisions["G", T]["verdict"], "pending")
        self.assertEqual(len(book.live), 5)
        self.assertNotIn("A", book.live)

    def test_held_not_replaced(self):
        p = plan()
        info = {"lotSz": "0.01", "minSz": "0.01", "tickSz": "0.1", "ctVal": "0.1"}
        b = Journal({"A": info}, policy("clock", [p], {}))
        b.admit(p)
        b.live["A"].start = T
        q = plan(score=10)
        q.t = T + DAY
        b.admit(q)
        self.assertEqual(b.decisions["A", q.t]["verdict"], "held")
        self.assertIs(b.live["A"].p, p)

    def test_favorable_path_stops(self):
        a = np.array(
            [px(0, 100, 101, 99, 100), px(1, 100, 105, 85, 94), px(2, 95, 130, 94, 125)]
        )
        row = {"start": T, "mode": "base", "side": 1, "fill": 100, "u": 2, "stop": 90}
        z = path(row, a, {T: 1, T + 900: 0.001}, T + 3 * DAY)
        self.assertEqual(z["peak_at"], T + 900)
        self.assertAlmostEqual(z["best24"], 2 * (5 - 0.1 - 0.0014 * 205))
        self.assertEqual(z["best72"], z["best24"])

    def test_negative_profit_skipped(self):
        r = {"start": T, "mode": "base", "side": -1, "fill": 100, "u": 1, "stop": 110}
        z = path(r, np.array([px(0, 100, 102, 100, 101)]), {}, T + 900)
        self.assertEqual(z["best72"], 0.0)
        self.assertEqual(z["coverage"], "end")
