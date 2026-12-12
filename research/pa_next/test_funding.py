import unittest

import numpy as np

from carry_probe import adverse_history
from minute import FEE, funding_stop, unit, walk
from test_allocation import T, request


class Funding(unittest.TestCase):
    def test_direction_and_clock(self):
        t = 1000000
        r = np.array(
            [[t - i * 28800, 0.001 if i % 2 else -0.002] for i in range(9, -1, -1)]
        )
        self.assertAlmostEqual(adverse_history(r, t, 1), 0.005)
        self.assertAlmostEqual(adverse_history(r, t, -1), 0.008)
        r[-1, 1] = 1.0
        self.assertAlmostEqual(adverse_history(r, t, 1), 0.005)
        self.assertIsNone(adverse_history(np.delete(r, 3, axis=0), t, 1))

    def test_stressed_floor(self):
        for d in (-1, 1):
            p = request(side=d).plan
            for remaining, gross in [(1, 0.0), (0.5, 1.0)]:
                x = funding_stop(p, 100.0, remaining, gross, 0.08, 0.4, 0.01)
                net = gross - 0.16 - 0.4 + remaining * (d * (x - 100.0) - 2 * FEE * x)
                intended = -unit(p) + remaining * p.entry * 0.0005
                self.assertGreaterEqual(net, intended - 1e-12)
                self.assertLess(net, intended + 0.011)

    def test_change_after_minute(self):
        a = [
            (T, 100, 100, 100, 100, 1),
            (T + 60, 100, 100, 99.1, 100, 1),
            (T + 120, 100, 100, 99.1, 100, 1),
        ]
        e = walk(
            request().plan,
            102,
            0.01,
            a,
            {T + 60: 0.005},
            "swing",
            owner="system",
            funding_guard=True,
        )
        self.assertEqual(e["exit_end"], T + 180)
        self.assertGreater(e["stop"], 99.0)
        self.assertGreater(e["stress_r"], -1.0)

    def test_gap_is_not_erased(self):
        a = [
            (T, 100, 100, 100, 100, 1),
            (T + 60, 100, 100, 99.1, 99.1, 1),
            (T + 120, 98, 98, 97, 97, 1),
        ]
        e = walk(
            request().plan,
            102,
            0.01,
            a,
            {T + 60: 0.005},
            "swing",
            owner="system",
            funding_guard=True,
        )
        self.assertEqual(e["reason"], "crossed_guard")
        self.assertEqual(e["overrun"], 1)

    def test_credit_cannot_widen(self):
        a = [
            (T, 100, 100, 100, 100, 1),
            (T + 60, 100, 100, 100, 100, 1),
            (T + 120, 100, 100, 100, 100, 1),
            (T + 180, 100, 100, 99, 99, 1),
        ]
        e = walk(
            request().plan,
            102,
            0.01,
            a,
            {T + 60: 0.005, T + 120: -0.009},
            "swing",
            owner="system",
            funding_guard=True,
        )
        self.assertGreater(e["stop"], 99.0)
        self.assertEqual(e["updates"], 1)
