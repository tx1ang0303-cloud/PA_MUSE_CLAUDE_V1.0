"""PA66 independent limit/stop path, boundary, and accounting tests."""

import unittest
from decimal import Decimal as D
from types import SimpleNamespace

import numpy as np

from proof66_check import oracle
from proof66_entry import METHODS, Combined, Waiting, decide, levels, manifest, strong
from proof66_study import decompose
from test_cushion56 import close


def plan(d=1):
    return SimpleNamespace(
        end=900,
        expiry=1800,
        side=d,
        entry=100.0,
        stop=100 - 2 * d,
        partial=100 + 5 * d,
        target=100 + 8 * d,
        gate=True,
    )


def prices():
    x = np.array([[t, 101, 102, 100.5, 101, 1] for t in range(900, 1800, 60)], float)
    x[0, 1:5] = [100, 101, 99, 101]
    return x


class Cases(unittest.TestCase):
    def setUp(self):
        self.p = plan()
        self.x = prices()

    def get(self, method="paid", owner="system"):
        return decide(self.p, 0.01, method, self.x, owner=owner)

    def test_manifest(self):
        manifest()

    def test_manual(self):
        self.assertRaises(ValueError, self.get, owner="manual")

    def test_unknown(self):
        self.assertRaises(ValueError, self.get, "early")

    def test_gate(self):
        self.p.gate = False
        self.assertRaises(ValueError, self.get)

    def test_order(self):
        self.p.stop = 101
        self.assertRaises(ValueError, self.get)

    def test_deadline(self):
        self.p.expiry = 1860
        self.assertRaises(ValueError, self.get)

    def test_tick(self):
        self.assertRaises(ValueError, levels, self.p, -0.1)

    def test_floor(self):
        for d in [-1, 1]:
            x, y = (D(str(v)) for v in levels(plan(d), 0.01))

            def net(a, d=d, x=x):
                return a * (10000 * d - 24) - x * (10000 * d + 19)

            self.assertTrue(net(y - d * D(".01")) < 0 <= net(y))

    def test_no_same_bar(self):
        r = self.get()
        self.assertEqual((r.armed, r.hit, r.code), (960, 0, "expired"))

    def test_crossing(self):
        self.x[1, 3] = 99.99
        self.assertEqual(self.get().hit, 960)

    def test_touch(self):
        self.x[1, 3] = 100
        self.assertFalse(self.get().hit)

    def test_initial_gap(self):
        self.x[0, 1] = 100.2
        self.assertEqual(self.get().code, "collar")

    def test_zero(self):
        self.x[0, 5] = 0
        self.assertEqual(self.get().code, "collar")

    def test_first_tie(self):
        self.x[0, 2:4] = [105, 98]
        self.assertEqual(self.get().code, "broken")

    def test_stop_gap_once_armed(self):
        self.x[1, 1:5] = [97, 97, 96, 96]
        self.assertEqual(self.get().hit, 960)

    def test_spent(self):
        self.x[0, 2] = 106
        self.assertEqual(self.get().code, "spent")

    def test_gap_target(self):
        self.x[1, 1:5] = [105, 106, 96, 97]
        self.assertEqual(self.get().code, "spent")

    def test_no_volume(self):
        self.x[:, 5] = 0
        self.assertEqual(self.get().code, "unconfirmed")

    def test_fee_proof(self):
        self.x[0, 4] = 100.10
        self.x[1, 3] = 99.9
        self.assertEqual(self.get("close").hit, 960)
        self.assertEqual(self.get().hit, 0)

    def test_lag(self):
        self.x[1, 3] = 99.5
        self.assertEqual(self.get("lag").armed, 1020)
        self.assertEqual(self.get("lag").hit, 0)

    def test_lag_stop(self):
        self.x[1, 3] = 97.5
        self.assertEqual(self.get("lag").code, "broken")

    def test_two(self):
        self.x[1, 5] = 0
        self.assertEqual(self.get("twice").armed, 1140)

    def test_last(self):
        self.x[:-1, 5] = 0
        self.x[-1, 1:5] = [100, 102, 99, 101]
        self.assertEqual(self.get().code, "late")

    def test_skip_expired(self):
        self.x[-1, 3] = 99.95
        self.assertEqual(self.get().hit, 1740)
        self.assertEqual(self.get().reserve(self.p, 100).release, 1800)

    def test_weak_minutes_dont_rearm(self):
        self.x[1:4, 1:5] = [99, 99.8, 98.7, 99.5]
        self.x[4, 1:5] = [99.5, 101, 99.3, 100]
        z = self.get("reclaim")
        self.assertEqual((z.armed, z.hit), (1020, 1140))

    def test_reset_and_reclaim_must_be_distinct(self):
        self.x[1, 1:5] = [101, 102, 99, 99]
        self.assertEqual(self.get("reclaim").code, "recollar")

    def test_no_reclaim(self):
        self.assertEqual(self.get("reclaim").code, "no_reset")

    def test_short(self):
        self.p = plan(-1)
        self.x[0, 4] = 99
        self.x[1, 1:5] = [99, 100.01, 98, 99]
        self.assertEqual(self.get().hit, 960)

    def test_short_history(self):
        self.x = self.x[:1]
        self.assertRaises(ValueError, self.get)

    def test_bad_clock(self):
        self.x[4, 0] += 60
        self.assertRaises(ValueError, self.get)

    def test_future_ignored(self):
        self.x[1, 3] = 99
        self.x[2:] = np.nan
        self.assertEqual(self.get().hit, 960)

    def test_state_terminal(self):
        w = Waiting(self.p, 0.01, "paid", owner="system")
        self.x[0, 3] = 97
        w.update(self.x[0])
        self.assertRaises(ValueError, w.update, self.x[1])

    def test_bad_ohlc(self):
        self.x[0, 4] = 103
        self.assertRaises(ValueError, self.get)

    def test_random_decimal_oracle(self):
        rng = np.random.default_rng(6612)
        for d in [-1, 1]:
            self.p = plan(d)
            for _ in range(100):
                a = rng.integers(-6, 7, 15).cumsum()
                a[0] = 0
                self.x[:, 1] = 100 + a / 10
                self.x[:, 2] = 100 + (a + rng.integers(2, 13, 15)) / 10
                self.x[:, 3] = 100 + (a - rng.integers(2, 13, 15)) / 10
                self.x[:, 4] = 100 + (a + rng.integers(-2, 3, 15)) / 10
                self.x[:, 5] = rng.integers(0, 10, 15)
                for method in METHODS:
                    r = self.get(method)
                    self.assertEqual(
                        (r.confirmed, r.armed, r.hit),
                        oracle(self.p, 0.01, self.x, method),
                    )


class Stops(unittest.TestCase):
    def test_close_position(self):
        self.assertFalse(strong(1, (99, 101, 99, 100)))
        self.assertTrue(strong(-1, (100, 101, 98, 99)))

    def test_body(self):
        self.assertFalse(strong(1, (101, 102, 97, 100.5)))

    def test_trial_identity(self):
        for rule in ("proof66_turn", "proof66_protect"):
            g = Combined(plan(), 0.01, rule)
            self.assertEqual(g.result()["trial"], rule)

    def test_directional_close_regression(self):
        for d in [-1, 1]:
            a, b = [
                Combined(plan(d), 0.01, rule)
                for rule in ("proof66_turn", "proof66_protect")
            ]
            for g in (a, b):
                close(g, 100 + d, 100)
            self.assertTrue(b.locks)
            self.assertFalse(a.locks)

    def test_weak_bar(self):
        g = Combined(plan(), 0.01, "proof66_turn")
        close(g, 101, 102)
        self.assertTrue(g.locks)

    def test_trim(self):
        g = Combined(plan(), 0.01, "proof66_protect")
        close(g, 102, left=0.5, sold=False)
        self.assertFalse(g.locks or g.edits)

    def test_tail(self):
        g = Combined(plan(), 0.01, "proof66_protect")
        close(g, 105, left=0.5, sold=True)
        self.assertTrue(g.edits and not g.locks)

    def test_no_tag(self):
        self.assertRaises(ValueError, Combined, plan(), 0.01, "unsupported")

    def test_opportunity_accounting(self):
        def row(z):
            return SimpleNamespace(
                tx={i: {"net": x} for i, x in enumerate(z)}, v={"net": sum(z)}
            )

        x = decompose(row([1]), row([2, -4, 3]))
        self.assertEqual((x["saved"], x["forgone"], x["changed"]), (4, 3, -1))
