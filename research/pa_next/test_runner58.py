"""Checks for lot sizing, direction, activation and the terminal ledger."""

import unittest
from types import SimpleNamespace

from runner_guard import Runner, cover, quantity
from runner_ledger import schedule
from runner_paths import manifest
from test_cushion56 import close


def guard(arm="confirm", side=1, target=None):
    p = SimpleNamespace(
        end=900,
        entry=100.0,
        partial=100 + 5 * side,
        target=target or 100 + 10 * side,
        side=side,
    )
    return Runner("runner_" + arm, p, 0.01)


def sale(g, m, op=None, stop=None):
    return close(g, m, op=op, left=0.5, sold=True, stop=stop)


def split(n=6, end=600, ready=360, trim=False):
    normal = {
        "first": 0 if trim else 120,
        "trim": 120 if trim else 0,
        "trim_px": 95,
        "half": 105,
        "entry_time": 60,
        "exit_end": 600,
        "final_px": 110,
        "reason": "target",
    }
    tail = {"ready": ready, "exit_end": end, "final_px": 115, "reason": "target"}
    return schedule(normal, tail, n, {"minSz": 1, "lotSz": 1})


class TestRunner(unittest.TestCase):
    def test_protocol(self):
        manifest()

    def test_round_down(self):
        self.assertEqual(quantity(0.10, 0.01, 0.01), (0.05, 0.03, 0.02))
        self.assertEqual(quantity(0.12, 0.01, 0.01), (0.06, 0.03, 0.03))

    def test_dust(self):
        self.assertEqual(quantity(6, 1, 2), (3.0, 3.0, 0.0))
        self.assertEqual(len(split(2)), 2)

    def test_bad_size(self):
        for n in (3, 0, -4, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                quantity(n, 1, 1)

    def test_side(self):
        for x in (True, 0, 2, 1.0):
            with self.assertRaises(ValueError):
                cover(100, 0.01, x)

    def test_fee_allowance(self):
        for d in (1, -1):
            for price in (99.0, 142.2, 0.0035):
                z = cover(price, 0.00001, d)
                margin = d * (z - price) - 0.0024 * z + 0.0019 * price
                self.assertGreaterEqual(margin, -1e-12)
                self.assertLess(margin, 0.0000101)

    def test_trend(self):
        for d in (1, -1):
            g = guard(side=d)
            close(g, 100 + 3 * d, 100)
            close(g, 100 + 4 * d, 100 + 3 * d)
            sale(g, 100 + 6 * d, 100 + 4 * d)
            self.assertEqual(g.ready, 1080)
            self.assertEqual(g.third, 100 + 15 * d)

    def test_excludes_opening(self):
        g = guard()
        close(g, 103, 100)
        sale(g, 106, 103)
        self.assertFalse(g.ready)

    def test_no_first(self):
        g = guard("fixed")
        close(g, 106, 104, left=0.5)
        self.assertFalse(g.ready)

    def test_defensive_cannot_extend(self):
        self.assertEqual([v[1] for v in split(trim=True)], [3, 3])

    def test_reversal(self):
        g = guard()
        close(g, 102, 100)
        close(g, 103, 104)
        sale(g, 106, 103)
        self.assertFalse(g.ready)

    def test_equal_high(self):
        g = guard()
        close(g, 102, 100)
        sale(g, 106, 103)
        sale(g, 106, 105)
        self.assertFalse(g.ready)

    def test_impossible_short(self):
        g = guard("fixed", -1, 20.0)
        sale(g, 94, 99)
        self.assertFalse(g.ready)

    def test_no_late_arming(self):
        self.assertEqual(len(split(ready=600)), 2)

    def test_simultaneous(self):
        rows = split()
        self.assertEqual([v[1] for v in rows], [3, 2, 1])
        self.assertEqual(rows[-1][0], rows[-2][0])

    def test_late_exit(self):
        self.assertEqual(split(end=1200)[-1], (1140, 1, 115, "target"))

    def test_fixed_after_first(self):
        g = guard("fixed")
        sale(g, 106, 103)
        self.assertEqual(g.ready, 960)
        self.assertFalse(g.touched)
        self.assertEqual(sale(g, 112, 106), cover(110, 0.01, 1))
        self.assertEqual(g.touched, 1020)

    def test_no_loosen(self):
        g = guard("lock")
        self.assertEqual(sale(g, 108, 106, 107), 107)
        self.assertFalse(g.levels)

    def test_midpoint(self):
        for d in (1, -1):
            g = guard("lock", d)
            sale(g, 100 + 7.49 * d, 100 + 6 * d)
            self.assertFalse(g.levels)
            sale(g, 100 + 7.5 * d, 100 + 7 * d)
            self.assertEqual(g.levels[-1][-1], cover(100 + 5 * d, 0.01, d))
            self.assertFalse(g.ready)


if __name__ == "__main__":
    unittest.main()
