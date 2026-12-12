import unittest
from dataclasses import replace

import numpy as np

from allocation import Slot, quality
from floor_probe import readplan
from legs_inputs import paths
from test_allocation import request
from test_legs import chart, plans
from window_account import Exposure, ceilings, shock_rate
from window_order import child, duration, inspect, outcomes, terminal

SPEC = {"tickSz": "0.01", "lotSz": "0.01", "minSz": "0.01", "ctVal": "1"}


class Waiting(unittest.TestCase):
    def setUp(self):
        self.r = dict(plans(chart())[-1], cohort="prior", reserved=0)
        self.p = readplan(self.r)
        self.t = self.p.end
        self.a = np.array(
            [[self.t + i * 60, 97, 97.8, 96, 97, 1000] for i in range(-15, 240)]
        )

    def row(self, n):
        return self.a[n + 15]

    def response(self, mode="checked"):
        return terminal(self.p, mode, inspect(self.p, self.a), self.a, SPEC, 100.0)

    def test_original_expiry(self):
        self.row(15)[2] = 98
        self.assertEqual(self.response("prior").reason, "expired")
        self.assertEqual(self.response("guard").reason, "trigger")
        self.assertEqual(self.response().reason, "missed")

    def test_single_opportunity(self):
        self.row(15)[2] = 98
        self.row(28)[2] = 99
        self.assertEqual(self.response().hit, self.t + 900)
        self.assertEqual(self.response().reason, "missed")

    def test_cancel_in_flight(self):
        self.row(2)[3] = 94
        self.row(3)[2] = 98
        self.assertEqual(self.response().reason, "trigger")

    def test_cancel_confirmed(self):
        self.row(2)[3] = 94
        self.row(4)[2] = 98
        z = self.response()
        self.assertEqual((z.reason, z.release, z.hit), ("invalid", self.t + 240, 0))
        self.assertEqual(self.response("prior").reason, "trigger")

    def test_first_minute_is_live(self):
        self.row(0)[2] = 98
        self.assertEqual(self.response().reason, "trigger")

    def test_tie_stop(self):
        self.row(1)[2:4] = [98, 94]
        self.assertEqual(self.response().reason, "trigger")
        _, bank = outcomes(self.r, {"BTC": SPEC}, self.a, np.empty((0, 2)))
        self.assertEqual(bank["reserve"]["reason"], "stop")
        self.assertEqual(bank["reserve"]["ambiguous"], 1)

    def test_shrink_uses_only_closed_minutes(self):
        self.a[16:31, 5] = 200.0
        self.row(31)[2] = 98
        self.row(31)[5] = 0.01
        z = self.response()
        self.assertEqual((z.cap, z.renewals, z.reason), (20.0, 2, "trigger"))

    def test_min_pair(self):
        self.a[16:31, 5] = 1.0
        z = self.response()
        self.assertEqual((z.reason, z.release), ("thin", self.t + 960))

    def test_cannot_read_future(self):
        self.row(16)[2] = 98
        before = self.response()
        self.a[32:, 2:4] = [105, 90]
        self.a[32:, 5] = 0.01
        self.assertEqual(self.response(), before)

    def test_zero_turnover(self):
        self.row(2)[2] = 99
        self.row(2)[5] = 0
        self.assertFalse(inspect(self.p, self.a).time)

    def test_gap(self):
        with self.assertRaises(ValueError):
            inspect(self.p, np.delete(self.a, 35, axis=0))

    def test_terminal_end(self):
        self.row(239)[2] = 98
        self.assertEqual(self.response().reason, "trigger")
        with self.assertRaises(ValueError):
            child(self.p, self.t + 14400)

    def test_short(self):
        x = request(symbol="TSLA", side=-1, market="stock").plan
        self.assertEqual(duration(x), 1800)
        a = np.array([[x.end + i * 60, 101, 101, 100.1, 101, 1] for i in range(30)])
        a[15, 3] = 100
        self.assertEqual(inspect(x, a).time, x.end + 900)
        self.assertEqual(child(x, x.end + 900).exit_by, x.exit_by)

    def test_original_anchor(self):
        q = child(self.p, self.t + 13200)
        self.assertEqual(q.known_at, self.t)
        self.assertEqual(q.exit_by, self.t + 72 * 3600)
        self.assertEqual(quality(q), quality(self.p))

    def test_legacy_path(self):
        self.row(2)[2:4] = [99, 94]
        f = np.empty((0, 2))
        expected = dict(paths(self.r, {"BTC": SPEC}, self.a, f))
        self.assertEqual(outcomes(self.r, {"BTC": SPEC}, self.a, f)[1], expected)


class Budgets(unittest.TestCase):
    def test_nonanticipation(self):
        r = request()
        slot = Slot(
            r.plan.key, r.plan.symbol, "system", "working", 1, 1, True, 0, "id", r
        )
        a = Exposure(slot, 20000, 13000, 2, 0.5, 0.5)
        b = replace(a, realized=-2, fill=15000, risk=0.2)
        self.assertEqual(a.slot(13000), b.slot(13000))
        self.assertEqual(a.slot(13000).state, "reserved")
        self.assertEqual(a.slot(13060).risk, 0.5)

    def test_budget_both_directions(self):
        for d in (-1, 1):
            p = request(side=d).plan
            cap = ceilings([p], [], {p.key: 1000}, 500)[p.key]
            self.assertAlmostEqual(cap * shock_rate(p, 0.01), 1.25)
            self.assertGreater(cap * shock_rate(p, 0.02), 1.25)

    def test_bad_estimate(self):
        with self.assertRaises(ValueError):
            shock_rate(request().plan, 0.0)

    def test_smaller_capacity(self):
        p = request().plan
        self.assertEqual(ceilings([p], [], {p.key: 1}, 500)[p.key], 1)
