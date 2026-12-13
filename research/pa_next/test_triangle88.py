"""Symmetry, chronology, combined slot selection, conservative cost reserve."""

import unittest
from dataclasses import asdict, replace

import numpy as np

from swing87_engine import policy
from test_swing87 import T, plan, px
from triangle88_carry import Buffer
from triangle88_extra import check, split
from triangle88_signal import choose, recognize, retest, scan, tips
from triangle88_verify import inspect, outcome
from wave71_rank import FOUR, midnight

SPEC = {"tickSz": "0.01", "market": "stock"}


def bars(d=1):
    b = np.tile([T, 103, 106, 100, 103, 1.0], (21, 1))
    b[:, 0] += np.arange(21) * FOUR
    b[[8, 12, 16], 2] = [110, 109, 108]
    b[[10, 14], 3] = [94, 97]
    b[18, 1:5] = [106, 110, 105, 109]
    b[19, 1:5] = [109, 110, 107, 108]
    b[20, 1:5] = [108, 111, 107, 110]
    if d < 0:
        b[:, 1:5] = 220 - b[:, [1, 3, 2, 4]]
    return b


def raw(d=1):
    x = np.repeat(bars(d), 16, axis=0)
    x[:, 0] = T + 900 * np.arange(len(x))
    return x


def daily(d=1):
    return {("A", midnight(T + i * FOUR)): (d * 0.11, 1, 4, 12) for i in [19, 20, 21]}


def plans(d=1, x=None):
    return list(scan("A", SPEC, raw(d) if x is None else x, daily(d), T, T + 22 * FOUR))


class TestTriangle(unittest.TestCase):
    def test_hash(self):
        check()

    def test_mirror(self):
        for d in [1, -1]:
            p = recognize(bars(d)[:19], d)
            self.assertTrue(p.narrow)
            self.assertEqual(p.turns, (8, 10, 12, 14, 16))
            self.assertEqual(p.width, 16)
            self.assertEqual(retest(bars(d)[19:], d, p), 2)
            x = plans(d)
            self.assertEqual([z.source for z in x], ["break", "retest"])
            for idea in x:
                inspect(
                    {k: str(v) for k, v in asdict(idea).items()}, raw(d), SPEC, daily(d)
                )

    def test_outside_resets(self):
        x = bars()
        x[16, 3] = 90
        self.assertIsNone(recognize(x[:19], 1))

    def test_equal_pivot(self):
        x = bars()
        x[15, 2] = 108
        self.assertEqual(tips(x[:18, 2], x[:18, 3]), [])

    def test_increasing_high(self):
        x = bars()
        x[8, 2] = 107
        self.assertFalse(recognize(x[:19], 1).narrow)

    def test_no_wick_entry(self):
        x = bars()
        x[18, 4] = 108
        self.assertIsNone(recognize(x[:19], 1))

    def test_prior_break(self):
        x = bars()
        x[17, 2:5] = [109, 100, 108.5]
        self.assertIsNone(recognize(x[:19], 1))

    def test_floor_breach(self):
        x = bars()
        p = recognize(x[:19], 1)
        x[19, 3] = 97
        self.assertIsNone(retest(x[19:], 1, p))

    def test_false_break_is_not_retest(self):
        x = raw()
        x[319, 4] = 107
        row = asdict(plans()[0])
        self.assertEqual(outcome(row, x, T + 21 * FOUR), "inside1")
        self.assertEqual(outcome(row, x, T + 20 * FOUR), "censored")
        self.assertEqual([a.source for a in plans(x=x)], ["break"])

    def test_only_known_history(self):
        a, b = plans()
        self.assertEqual(plans(x=raw()[:304]), [a])
        self.assertEqual(plans(x=raw()[:335]), [a])
        self.assertGreater(b.t, a.t)
        self.assertEqual(b.origin, a.t)
        self.assertEqual(b.ttl, 28800)

    def test_end_volume(self):
        z = raw()
        z[303, 5] = 0
        self.assertEqual(plans(x=z), [])

    def test_gap(self):
        self.assertFalse(plans(x=np.delete(raw(), 80, axis=0)))

    def test_reselect_and_legacy_priority(self):
        a, b = plans()
        parent = replace(b, source="parent", flag=True)
        self.assertEqual(choose([parent, b], "mix"), [parent])
        self.assertEqual(choose([a, b], "pull"), [b])
        self.assertEqual(choose([a, b], "range"), [a])

    def test_partition(self):
        a, b = plans()
        parent = replace(b, s="OTHER", source="parent", m="crypto")
        g = split([a, b, parent])
        self.assertEqual(g["divide"], [a, parent])
        self.assertEqual(g["coin"], [parent])
        self.assertEqual(g["stocks"], [a])
        self.assertEqual({p.s for p in g["confirm"]}, {"A", "OTHER"})


class TestReserve(unittest.TestCase):
    def start(self, d, top=112):
        p = plan(d=d)
        h = Buffer(p, policy("clock", [p], {}), 0.001, (2, 2, 1, 100))
        h.step(T, px(0, 100, top, 99, top - 1, d), 0.0)
        return h

    def test_reserve_and_cost(self):
        for d in (1, -1):
            h = self.start(d)
            self.assertEqual(h.updates[0][0], T + 900)
            self.assertGreaterEqual(h.pnl(h.stop) + 1e-9, 0.02)
            h.step(T + 900, px(1, 108, 109, 98, 102, d), 0.00005 * d)
            self.assertEqual(h.tag, "protected")
            self.assertGreater(h.cash, 0)

    def test_only_before_tp(self):
        for x in (109, 121):
            self.assertFalse(self.start(1, x).updates)

    def test_gap_still_loses(self):
        h = self.start(1)
        h.step(T + 900, px(1, 99, 100, 98, 99), 0.0)
        self.assertEqual(h.tag, "gap_stop")
        self.assertLess(h.cash, 0.0)

    def test_large_carry_still_loses(self):
        h = self.start(-1)
        h.step(T + 900, px(1, 108, 109, 98, 102, -1), -0.001)
        self.assertLess(h.cash, 0.0)
