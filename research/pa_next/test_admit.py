import unittest
from dataclasses import replace

import numpy as np

from admit import CheckCapacity, evidence
from admit_budget import AccountBudget
from edge_budget import shock_rate
from payoff_study import ranking
from test_allocation import T, pending, position, request
from test_edge import simulate
from test_legs import chart, plans


class Signals(unittest.TestCase):
    def setUp(self):
        self.b = chart()[:-2]
        self.p = ranking(plans(self.b)[0], "floor")

    def test_requirements(self):
        a = evidence(self.p, self.b, 90.0, 1)
        self.assertTrue(a.volume and a.cost and a.aligned)
        self.assertEqual((a.depth, a.normal_range), (4.0, 2.0))
        self.assertFalse(a.allow("focus"))
        self.assertTrue(a.allow("pooled"))
        self.assertFalse(evidence(self.p, self.b, 89.999, 1).volume)
        self.assertFalse(evidence(self.p, self.b, 0.0, 1).allow("pooled"))

    def test_shallower(self):
        self.b[-2, 3] -= 1
        p = ranking(plans(self.b)[0], "floor")
        a = evidence(p, self.b, 100.0, 0)
        self.assertTrue(a.allow("focus"))
        self.assertFalse(a.allow("breadth"))

    def test_short(self):
        self.b[:, 1:5] = 200 - self.b[:, [1, 3, 2, 4]]
        a = evidence(ranking(plans(self.b)[0], "floor"), self.b, 100.0, -1)
        self.assertEqual(a.depth, 4.0)
        self.assertTrue(a.aligned)

    def test_prefix(self):
        with self.assertRaises(ValueError):
            evidence(self.p, chart(), 90.0, 1)
        with self.assertRaises(ValueError):
            evidence(self.p, self.b[:-1], 90.0, 1)

    def test_invalid(self):
        for cap, state in [(np.nan, 0), (100, True), (50, 2), (-1, 0)]:
            with self.assertRaises(ValueError):
                evidence(self.p, self.b, cap, state)
        with self.assertRaises(ValueError):
            evidence(replace(self.p, gate=False), self.b, 90.0, 0)

    def test_after_cancel(self):
        p = self.p
        z = np.array(
            [[p.end + 60 * i, 97.0, 97.4, 96.6, 97.1, 1000.0] for i in range(-15, 15)]
        )
        z[13, 5] = z[15, 5] = 500.0
        delay = CheckCapacity([p], lambda _: z)
        self.assertEqual(delay.cap(p, p.end + 60, 10.0), 0.0)
        z[15, 5] = 1000.0
        delay = CheckCapacity([p], lambda _: z)
        self.assertEqual(delay.cap(p, p.end + 60, 10.0), 10.0)


class Protection(unittest.TestCase):
    def test_quarter(self):
        for d in (1, -1):
            e, trace = simulate(
                direction=d,
                overlay="staged",
                special={14: (99.95, 99.97, 99.9, 99.95, 20)},
            )
            self.assertEqual(e["protected"], e["entry_time"] + 900)
            self.assertEqual(e["trim"], 0)
            self.assertEqual(e["reason"], "gap_stop")
            self.assertTrue(all(d * (b - a) >= 0 for _, _, a, b, *_ in trace))

    def test_no_early(self):
        e, _ = simulate(overlay="staged", special={1: (99.95, 99.97, 99.9, 99.95, 20)})
        self.assertEqual(e["protected"], 0)
        self.assertGreater(e["trim"], 0)

    def setUp(self):
        self.p = request().plan
        self.q = AccountBudget("protect")

    def ceiling(self, cash, held=()):
        return self.q.restrict(T, [self.p], held, {self.p.key: 9999.0}, cash)[
            self.p.key
        ] * shock_rate(self.p, 0.02)

    def test_scale(self):
        self.assertAlmostEqual(self.ceiling(500), 1.25)
        self.q.settled(T - 4, 498.75)
        self.assertAlmostEqual(self.ceiling(498.75), 498.75 * 0.0025 / 2)
        self.q.settled(T - 3, 497.50)
        self.assertAlmostEqual(self.ceiling(497.50), 497.5 * 0.0025 / 4)
        self.q.settled(T - 2, 500.1)
        self.assertAlmostEqual(self.ceiling(500.1), 500.1 * 0.0025)

    def test_retained(self):
        self.q.settled(T - 4, 503.0)
        self.q.settled(T - 2, 501.8)
        self.assertEqual(self.q.floor(), 501.5)
        self.assertAlmostEqual(self.ceiling(501.8), 0.3)
        old = replace(pending(), margin=10.0)
        self.assertEqual(self.ceiling(501.8, [old]), 0.0)
        self.q.settled(T - 1, 501.0)
        self.assertEqual(self.ceiling(501.0), 0.0)

    def test_manual_or_bad_clock(self):
        with self.assertRaises(ValueError):
            self.ceiling(500, [position("BTC")])
        self.q.settled(T + 60, 503.0)
        with self.assertRaises(ValueError):
            self.ceiling(503.0)
        with self.assertRaises(ValueError):
            self.q.settled(T + 60, 505.0)
        with self.assertRaises(ValueError):
            self.q.settled(T + 120, float("nan"))

    def test_empty_budget(self):
        self.q.settled(T - 2, 493.75)
        self.assertEqual(self.ceiling(493.75), 0.0)
        self.q.settled(T - 1, 500)
        self.assertEqual(self.ceiling(500, [pending()] * 5), 0.0)
