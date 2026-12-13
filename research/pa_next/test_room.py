"""Point-in-time, symmetry, independent cohort and price-scale checks."""

import unittest

import numpy as np

from opening_paths import outside_collar
from payoff_study import ranking
from recent_inputs import SHIFT, date
from room_features import FEATURES, analog, describe, selected
from room_forecast import clears, cutoff, decisions, score
from room_stats import placebo
from test_opening_range import OPEN, PULL, B, bars, check


def case(d=1):
    z = bars(B, PULL, d=d)
    p = ranking(check(z)[1], "floor")
    m = np.array(
        [[p.end - 900 + i * 60, 110, 110.95, 109.95, 110.5, 1] for i in range(15)],
        float,
    )
    m[0, 3] = 109.9
    m[-1, 2] = 111
    m[-1, 4] = 110.9
    if d == -1:
        m[:, 1:5] = 200 - m[:, [1, 3, 2, 4]]
    days = []
    for i in range(20, 0, -1):
        a = OPEN - i * 86400
        day = np.array(
            [[a + j * 900, 100, 115, 99.99, 100, 5000] for j in range(26)], float
        )
        if d == -1:
            day[:, 1:5] = 200 - day[:, [1, 3, 2, 4]]
        days.append((a, a + 23400, day))
    return p, 0.01, OPEN, OPEN + 23400, days, z, m


def sample(n=103):
    x = []
    y = {}
    for j in range(n):
        k = str(j)
        x.append(
            dict(
                **{f: 0.1 * (j % 9) for f in FEATURES},
                key=k,
                stamp=SHIFT - 9000 - j * 100,
                n=20,
                rank=1,
            )
        )
        y[k] = {
            "net_r": float(j % 3 - 1),
            "dead": int(j % 3 == 0),
            "settled": SHIFT - 6000 - j,
        }
    return x, y


class Bars(unittest.TestCase):
    def test_mirror(self):
        for d in (1, -1):
            row = describe(*case(d), owner="system")
            self.assertEqual(
                (row["n"], row["cover"], row["hits"], row["push"], row["room_push"]),
                (20, 20, 20, 1, 1),
            )

    def test_no_manual(self):
        for name in ("manual", "unknown", "mixed"):
            with self.assertRaises(ValueError):
                describe(*case(), owner=name)

    def test_cannot_consume_next_quote(self):
        args = list(case())
        args[-1][:, 0] += 60
        with self.assertRaises(ValueError):
            describe(*args, owner="system")

    def test_prior_history_requires_boundary(self):
        args = case()
        a, b, m = args[4][-1]
        args[4][-1] = (a + 86400, b + 86400, m)
        with self.assertRaises(ValueError):
            describe(*args, owner="system")

    def test_sparse_history_does_not_qualify(self):
        args = case()
        for _, _, m in args[4][:6]:
            m[-1, 5] = 0
        row = describe(*args, owner="system")
        self.assertEqual((row["n"], row["room"], row["range"]), (14, 0, 0))

    def test_same_bar_stop_before_target(self):
        for d in (1, -1):
            args = case(d)
            p, h = args[:2]
            a = args[4][0][2]
            a[6, 2:4] = [120, 80]
            self.assertEqual(analog(p, h, a, 6, 4)[:2], (0, 0))
            self.assertIsNone(analog(p, h, a, 6, 3))

    def test_wait_for_completed_five_minute_bars(self):
        args = case()
        args[-1][5:10, 5] = 0
        self.assertEqual(describe(*args, owner="system")["push"], 0)

    def test_formula_uses_risk_units(self):
        for v in (1.0, 1e-8, 1e6):
            self.assertTrue(clears(v * 0.0001, v))
            self.assertFalse(clears(v * 1e-9, v))
            self.assertFalse(clears(-v, v))
        with self.assertRaises(ValueError):
            clears(1.0, 0.0)

    def test_trigger_gap(self):
        for d in (-1, 1):
            p = case(d)[0]
            self.assertTrue(outside_collar(p, p.entry + d, 0.01))
            self.assertFalse(outside_collar(p, p.entry, 0.01))
            with self.assertRaises(ValueError):
                outside_collar(p, float("nan"), 0.01)

    def test_unknown_rule_fails(self):
        with self.assertRaises(ValueError):
            selected({}, "deploy")


class Models(unittest.TestCase):
    def test_freeze(self):
        self.assertEqual(cutoff(SHIFT - 60), date("09-01"))
        self.assertEqual(cutoff(SHIFT), SHIFT)
        self.assertEqual(cutoff(date("12-01")), SHIFT)

    def test_discard_late_reserve_and_sparse(self):
        x, y = sample()
        x[-1]["rank"] = 13
        y["101"]["settled"] = SHIFT
        x[-3]["n"] = 14
        details, fn = score(x, y, SHIFT)
        self.assertEqual(details["count"], 100)
        self.assertTrue(fn)
        y["99"]["settled"] = SHIFT + 1000
        self.assertIsNone(score(x, y, SHIFT)[1])

    def test_block_future_and_transfer_outcomes(self):
        x, y = sample()
        q = dict(x[0], rank=19, stamp=SHIFT, key="new")
        p, _ = decisions([q], y, training=x)
        y["new"] = {"net_r": 999, "dead": 1, "settled": SHIFT + 5}
        z, _ = decisions([q], y, training=x)
        self.assertEqual(p, z)
        self.assertIsNotNone(p[0]["net_hat"])

    def test_far_future_rows_do_not_change_past(self):
        x, y = sample()
        q = dict(x[0], stamp=SHIFT, key="q")
        a, _ = decisions([*x, q], y)
        future = dict(q, stamp=SHIFT + 2000, key="unseen")
        y["unseen"] = {"net_r": -999, "dead": 1, "settled": SHIFT + 6000}
        b, _ = decisions([*x, q, future], y)
        self.assertEqual(a, b[:-1])

    def test_placebo_preserves_strata(self):
        a = [
            {"market": m, "family": "rejection", "stamp": SHIFT, "net_r": y}
            for m, y in [("stock", 1.0), ("crypto", -2.0)]
        ]
        t = placebo(a, [True, False], np.random.default_rng(1), 99)
        self.assertEqual((t["exchangeable"], t["matched"], t["p_upper"]), (0, 1.0, 1.0))
        self.assertIsNone(placebo(a, [False] * 2, np.random.default_rng(1))["p_upper"])
