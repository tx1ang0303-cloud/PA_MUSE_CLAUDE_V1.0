import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from channel82_clock import Anchored, check_expiry
from channel82_diag import shuffle
from channel82_signal import ARMS, assess, channel
from channel82_wait import Position, Waiting, confirm
from test_follow73 import P, feed
from trend70_data import START


def make(route="held", d=1, bar=900, flag=True, cls=Position):
    p = replace(P, side=d, level=100 - d * 0.2, stop=100 - d * 2)
    flags = frozenset([(p.s, p.t)]) if flag else frozenset()
    return cls(
        p, Waiting(route=route, bar=bar, flags=flags), 0.01, (100, 1.0, 1.0, 100.0)
    )


def history(d):
    x = np.zeros((304, 6))
    x[:, 0] = np.arange(START - 304 * 900, START, 900)
    x[:, 5] = 1
    for i in range(19):
        h = {4: 110, 11: 120, 18: 132}.get(i, 107)
        x[i * 16 : i * 16 + 16, 1:5] = [
            100,
            h,
            90 if i == 0 else 95,
            125 if i == 18 else 100,
        ]
    if d < 0:
        x[:, 1:5] = 230 - x[:, [1, 3, 2, 4]]
    return x


class Geometry(unittest.TestCase):
    def test_freeze_and_mirror(self):
        confirm()
        for d in (1, -1):
            p = SimpleNamespace(t=START, pushes=2, side=d)
            x = history(d)
            c = assess(p, x)
            self.assertTrue(c.wick)
            self.assertFalse(c.shrinking)
            self.assertEqual(c.line, 130 if d > 0 else 100)
            f = x[-16:].copy()
            f[:, 0] += 14400
            f[:, 2] += 999
            self.assertEqual(assess(p, np.vstack([x, f])), c)
            x[-1, 0] += 1
            with self.assertRaises(ValueError):
                assess(p, x)

    def test_missing_turnover_and_push(self):
        a = history(1)
        a[90:112, 5] = 0
        p = SimpleNamespace(t=START, pushes=2, side=1)
        u = assess(p, a)
        self.assertEqual(u.status, "inactive")
        self.assertTrue(all(u.admit(k) for k in ARMS))
        a = history(1)
        a[4 * 16 : 5 * 16, 2] = 108
        a[3 * 16 : 4 * 16, 2] = 108
        self.assertEqual(
            assess(SimpleNamespace(t=START, pushes=1, side=1), a).status, "early"
        )

    def test_edges(self):
        for exp, high, close in [
            ((False, False, False), 130, 130),
            ((False, True, False), 131, 130),
            ((False, False, False), 131, 130.01),
            ((True, False, True), 129.99, 125),
        ]:
            z = channel(4, 11, 110, 120, high, close, 1)
            self.assertEqual((z.shrinking, z.wick, z.slow), exp)
            self.assertNotEqual(z.admit("protect"), z.admit("opposite"))
        self.assertFalse(
            channel(3, 13, 0.000001, 0.000002, 0.000003, 0.000003, 1).shrinking
        )

    def test_placebo(self):
        def row(val, closed, side):
            return {
                "market": "crypto",
                "start": START,
                "side": side,
                "old": val,
                "excluded": closed,
            }

        z = shuffle([row(9, 1, -1), row(-2, 1, 1), row(1, 0, 1)])
        self.assertEqual(z["actual"], -7)
        self.assertEqual((z["movable"], z["choices"]), (1, 2))
        self.assertTrue(0.47 < z["fraction_at_least"] < 0.53)


class Entry(unittest.TestCase):
    def test_no_pre_entry_funding_or_peak(self):
        for d in (1, -1):
            h = make(d=d)
            feed(h, 0, 99.6, 101, 99.5, 100.2)
            self.assertEqual(h.phase, "limit")
            self.assertFalse(h.start)
            feed(h, 1, 101, 109, 100, 101)
            self.assertFalse(h.start)
            feed(h, 2, 101, 110, 99.99, 100.6, rate=0.02)
            self.assertEqual(h.start, START + 1800)
            self.assertTrue(h.intrabar)
            self.assertEqual(h.carry, 0)
            self.assertFalse(h.be or h.tp or h.tag)
            feed(h, 3, 100, 100.2, 99.8, 100.1, rate=0.001)
            self.assertAlmostEqual(h.carry, d * 0.001 * (100 + d * 0.6))

    def test_minute_clock(self):
        for d in (1, -1):
            h = make(d=d, bar=60)
            for i in range(14):
                feed(h, i)
                self.assertFalse(h.start or h.confirmed)
            feed(h, 14, volume=0)
            self.assertEqual(h.confirmed, START + 900)
            self.assertFalse(h.start)
            feed(h, 15, 99.9, 101, 99.6, 100.7)
            self.assertFalse(h.intrabar)
            self.assertEqual(h.start, h.confirmed)

    def test_reclaim_no_same_bar(self):
        for route in ("retry", "either", "held"):
            h = make(route)
            feed(h, 0, 99.5, 101, 99, 100)
            self.assertFalse(h.start)
            if route == "held":
                self.assertEqual(h.tag, "filtered")
                continue
            feed(h, 1, 99.6, 99.9, 99, 99.5)
            self.assertFalse(h.start)
            feed(h, 2, 99.5, 100.3, 99, 100.1)
            self.assertEqual(h.phase, "retry")
            self.assertEqual(h.start, START + 1800)

    def test_invalid_first_extreme(self):
        for d in (1, -1):
            h = make(d=d)
            feed(h, 0, 99, 103, 97.5, 102)
            self.assertEqual(h.tag, "invalid")
            self.assertFalse(h.start)
            h = make(d=d)
            feed(h, 0, 100.1, 103, 99.5, 102)
            self.assertEqual(h.tag, "chase")
            self.assertFalse(h.start)

    def test_deadline(self):
        check_expiry()
        for d in (1, -1):
            a, b = make("either", d), make("either", d, cls=Anchored)
            for h in (a, b):
                feed(h, 0)
                for i in range(1, 6):
                    feed(h, i, 100.2, 100.7, 100.1, 100.2)
                for i in range(6, 96):
                    feed(h, i)
                self.assertEqual(h.start, START + 5400)
            self.assertEqual(b.tag, "time")
            self.assertEqual(b.end, START + 86400)
            self.assertFalse(a.tag)
            for i in range(96, 102):
                feed(a, i)
            self.assertEqual(a.end, b.end + 5400)
            self.assertAlmostEqual(a.cash, b.cash)

    def test_anchor_requires_trade(self):
        b = make("either", cls=Anchored)
        for i in range(95):
            feed(b, i)
        feed(b, 95, volume=0)
        self.assertFalse(b.tag)
        feed(b, 96)
        self.assertEqual(b.end, START + 86400 + 900)
        self.assertEqual(b.tag, "time")

    def test_gap_cost(self):
        for d in (1, -1):
            h = make(d=d)
            feed(h, 0)
            feed(h, 1, 95, 102, 93, 100)
            self.assertEqual(h.tag, "gap_stop")
            self.assertEqual(h.e, 100)
            self.assertEqual(h.x, 100 - d * 5)
            self.assertLess(h.cash, -5)

    def test_unchanged_when_unflagged(self):
        for route in ("guard", "held", "either", "universal"):
            h = make(route, flag=False)
            feed(h, 0)
            self.assertEqual(h.start, 0 if route == "universal" else START)
