import unittest

import numpy as np

from account import amounts, run
from minute import walk
from swing_setup import pivot_stream
from swing_study import cash_cap, passes, weekly
from test_allocation import T, request
from test_minute import SPEC


def path(bars, kind="limit", d=1, mode="swing"):
    return walk(
        request(side=d).plan,
        100 + 2 * d,
        0.01,
        [(T + i * 60, *row) for i, row in enumerate(bars)],
        {},
        mode,
        owner="system",
        order=kind,
        hours=72,
    )


class Swings(unittest.TestCase):
    def test_pivot_confirmation(self):
        h = np.array([2, 3, 5, 4, 3, 4])
        l = np.array([1, 1, 1, 1, 1, 1])
        self.assertEqual(pivot_stream(h, l), [(4, 1, 2)])
        l[2] = 0
        self.assertEqual(pivot_stream(h, l), [])

    def test_passive_touch_only(self):
        self.assertIsNone(path([(101, 101, 100, 100, 1)] * 15))
        self.assertIsNone(path([(99, 100, 99, 100, 1)] * 15, d=-1))

    def test_passive_no_retroactive_target(self):
        a = path([(105, 106, 99.8, 100.5, 1), (100.5, 101, 98, 98, 1)])
        self.assertEqual((a["reason"], a["first"], a["ambiguous"]), ("stop", 0, 1))
        self.assertEqual(a["entry"], 100)
        self.assertLess(a["net_r"], 0)
        b = path([(96, 100.3, 95, 99, 1), (99, 102, 99, 101, 1)], d=-1)
        self.assertEqual((b["reason"], b["first"], b["ambiguous"]), ("stop", 0, 1))
        self.assertLess(b["net_r"], 0)

    def test_gap_through_passive(self):
        a = path([(97, 99, 97, 98, 1)])
        self.assertEqual(a["reason"], "gap_stop")
        self.assertAlmostEqual(a["gross_r"] * a["unit"], -3)

    def test_capped_gap_no_retry(self):
        self.assertIsNone(
            path([(101, 101, 99, 100, 1), (100, 105, 100, 105, 1)], "capped")
        )
        self.assertIsNone(path([(99, 101, 99, 100, 1)], "capped", -1))

    def test_capped_price(self):
        a = path([(100, 105, 99.9, 104, 1)], "capped")
        self.assertAlmostEqual(a["entry"], 100.05)
        b = path([(100, 100.1, 95, 96, 1)], "capped", -1)
        self.assertAlmostEqual(b["entry"], 99.95)
        self.assertEqual(a["reason"], "target")

    def test_first_protects_next_bar_only(self):
        a = path([(100, 102.5, 99.9, 102, 1)] * 15 + [(99, 102, 98, 100, 1)])
        self.assertGreater(a["stop"], 100)
        self.assertEqual(a["exit_end"], T + 960)
        self.assertEqual(a["reason"], "gap_stop")

    def test_follow_breakout_trail(self):
        a = path(
            [(100, 102.1, 99.9, 102, 1)]
            + [(102, 103, 101.6, 102, 1)] * 74
            + [(101.9, 102, 101, 101.2, 1)]
        )
        self.assertGreater(a["stop"], 101.5)
        self.assertEqual(a["updates"], 2)

    def test_last_minute_limit(self):
        bars = [(101, 101, 101, 101, 1)] * 15 + [(100, 105, 99.8, 104, 1)]
        self.assertIsNone(path(bars))

    def test_causality_and_freshness(self):
        a = np.array([(T + 60 * (i - 15), 1, 1, 1, 1, 500.0) for i in range(16)])
        self.assertEqual(cash_cap(a, T), 50)
        a[15, 5] = 0
        self.assertEqual(cash_cap(a, T), 50)
        a[14, 5] = 0
        self.assertEqual(cash_cap(a, T), 0)
        self.assertEqual(cash_cap(a[1:], T), 0)
        a[14, 5] = 50
        a[:4, 5] = 0
        self.assertEqual(cash_cap(a, T), 0)

    def test_invalid_quantity_and_missing_cap(self):
        p = request().plan
        self.assertIsNone(amounts(p, SPEC, 500, notional=0.4))
        self.assertIsNone(amounts(p, SPEC, 500, notional=float("nan")))
        self.assertLessEqual(amounts(p, SPEC, 500, notional=10)[2], 10)
        _, d, _, n = run(
            [p], {"ETH": SPEC}, lambda p: self.fail("read outcome"), "bounded", caps={}
        )
        self.assertFalse(d)
        self.assertEqual(n["stale_or_thin"], 1)

    def test_week_resampling_is_clustered(self):
        row = dict(signal=3600, net=2.0, stress=1.0)
        a = weekly([row, dict(row, net=-2, stress=-1)], 0, 4 * 7 * 86400)
        self.assertEqual(a["interval"], [0, 0])
        self.assertFalse(passes(dict(a, n=50, net=1, stress=1, missing=0)))
        self.assertFalse(passes(dict(n=200, net=50, stress=-1, missing=0)))
        self.assertFalse(passes(dict(n=29, net=10, stress=1, missing=0)))
