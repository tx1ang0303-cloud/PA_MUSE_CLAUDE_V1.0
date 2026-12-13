import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from allocation import SplitPlan
from level_setup import clearance, retest
from level_study import select
from wave_inputs import eligible


def parent(d=1):
    setup = "H1" if d > 0 else "L1"
    return SplitPlan(
        f"pa1/crypto/BTC/9000/{setup}/{d}",
        "BTC",
        "crypto",
        setup,
        d,
        9000,
        9900,
        100 + 10 * d,
        100 - 5 * d,
        100 + 55 * d,
        None,
        9000,
        1800,
        8100,
        9000,
        100 + 30 * d,
        True,
    )


def bars(d=1, *rows):
    seq = []
    for j, (o, h, l, c) in enumerate(rows):
        if d < 0:
            o, h, l, c = 200 - o, 200 - l, 200 - h, 200 - c
        seq.extend([9000 + 900 * j + 60 * i, o, h, l, c, 1000] for i in range(15))
    return np.array(seq, dtype=float)


class PriorLevelTest(unittest.TestCase):
    def test_halfway_is_inclusive(self):
        for side in (1, -1):
            z = bars(side, (104, 106, 102, 105))
            p = retest(parent(side), 100, 100 + side * 4, z, 0.1, owner="system")
            self.assertEqual(p["entry"], 100 + side * 6.1)
            self.assertEqual(p["stop"], 100 + side * 1.9)
            self.assertEqual(p["partial"], parent(side).entry)
            self.assertEqual(p["target"], parent(side).partial)
            self.assertEqual(p["direct"], 0)

    def test_direct_test_and_late_confirmation(self):
        for d in (1, -1):
            z = bars(d, (104, 104, 99, 100), (100, 103, 100, 102))
            self.assertIsNone(
                retest(parent(d), 100, 100 + 4 * d, z[:15], 0.1, owner="system")
            )
            q = retest(parent(d), 100, 100 + 4 * d, z, 0.1, owner="system")
            self.assertEqual(
                (q["end"], q["extreme_end"], q["direct"]), (10800, 9900, 1)
            )
            self.assertEqual(q["stop"], 100 - 1.1 * d)

    def test_break_before_rejection(self):
        for high, low in [(110, 100), (108, 95), (112, 93)]:
            z = bars(1, (104, high, low, 107), (103, 106, 102, 105))
            self.assertIsNone(retest(parent(), 100, 104, z, 0.1, owner="system"))

    def test_nontrading(self):
        z = bars(1, (104, 106, 102, 105))
        z[6, 5] = 0
        self.assertIsNone(retest(parent(), 100, 104, z, 0.1, owner="system"))
        z[6, 0] += 60
        with self.assertRaises(ValueError):
            retest(parent(), 100, 104, z, 0.1, owner="system")

    def test_no_future_and_manual(self):
        z = bars(1, (104, 106, 102, 105), (105, 108, 104, 107))
        p = retest(parent(), 100, 104, z[:15], 0.1, owner="system")
        z[15:] = np.nan
        self.assertEqual(p, retest(parent(), 100, 104, z, 0.1, owner="system"))
        with self.assertRaises(ValueError):
            retest(parent(), 100, 104, z, 0.1, owner="manual")
        with self.assertRaises(ValueError):
            retest(parent(), 100, 104, z[:14], 0.1, owner="system")

    def test_session_deadline(self):
        z = bars(1, (104, 106, 102, 105))
        self.assertIsNone(
            retest(replace(parent(), exit_by=10800), 100, 104, z, 0.1, owner="system")
        )

    def test_obstacle_inside_collar(self):
        for d in (1, -1):
            p = parent(d)
            prior = {
                "symbol": "BTC",
                "market": "crypto",
                "end": 8100,
                "a_high": 150,
                "a_low": 50,
                "b_high": 140,
                "b_low": 60,
                "b_close": 100,
                "edge": 100,
            }
            self.assertEqual(clearance(p, prior)["clear"], 1)
            for v in (0, 0.001):
                r = clearance(p, dict(prior, b_close=p.entry + d * v))
                self.assertEqual((r["level"], r["clear"]), ("b_close", 0))
                self.assertLess(float(r["space"]), 0)
            with self.assertRaises(ValueError):
                clearance(p, dict(prior, end=p.end))
            with self.assertRaises(ValueError):
                clearance(p, dict(prior, symbol="ETH"))

    def test_band_boundary(self):
        rows = [
            {"start": 100, "end": 200, "rank": i, "symbol": str(i)}
            for i in (1, 20, 21, 40, 41, 60, 61)
        ]
        self.assertEqual(set(eligible(rows)), {"1", "20"})
        self.assertEqual(set(eligible(rows, cutoff=40)), {"1", "20", "21", "40"})
        self.assertEqual(set(eligible(rows, cutoff=60, after=40)), {"41", "60"})
        with self.assertRaises(ValueError):
            eligible(rows, cutoff=60)

    def test_combined_first_eligible_only(self):
        plans = {i: SimpleNamespace(key=i, end=i, symbol="BTC") for i in range(3)}
        table = {
            i: {
                "rank": 0,
                "clear": int(i > 0),
                "parent": 5,
                "family": "double" if i == 2 else "retest",
            }
            for i in plans
        }
        db = SimpleNamespace(
            table=table, plans=plans, pending={}, events={"bounce": {}, "hour": {}}
        )
        self.assertEqual([p.key for p in select(db, "all", "combined").seq], [1])
        self.assertEqual([p.key for p in select(db, "all", "hour").seq], [1])
