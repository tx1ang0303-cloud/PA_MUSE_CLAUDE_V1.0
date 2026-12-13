"""Mirrored causal limits and adverse OHLC ordering in PA47."""

import unittest

import numpy as np

from minute import walk
from payoff_study import ranking
from pull_paths import labels, outcome, price_plan
from pull_review import expected
from test_opening_range import PULL, B, bars, check


def case(side=1, method="edge"):
    raw = bars(B, PULL, d=side)
    r = check(raw)[1]
    p = ranking(r, "floor")
    q = price_plan(p, r["edge"], raw[-1], 0.01, method, owner="system")
    u = np.array(
        [[p.end + 60 * i, 110.6, 110.8, 110.4, 110.6, 10000] for i in range(15)], float
    )
    return p, q, raw[-1], u


def entry(q, u, arm, owner="system", trial="runner", wait=15):
    return walk(
        q,
        q.partial,
        0.01,
        u,
        {},
        "swing",
        owner=owner,
        order="capped",
        hours=72,
        funding_guard=True,
        premise=110,
        stage_rule="reserve",
        overlay="staged",
        not_before=arm,
        entry_test="resting",
        wait_minutes=wait,
        take_bounce=True,
        trial=trial,
    )


class Pull(unittest.TestCase):
    def test_reject_non_system(self):
        p, q, s, u = case()
        for owner in ("manual", "mixed", "unknown"):
            with self.assertRaises(ValueError):
                price_plan(p, 110, s, 0.01, "edge", owner=owner)
            with self.assertRaises(ValueError):
                entry(q, u, p.end, owner=owner)

    def test_reject_unknown_mode(self):
        with self.assertRaises(ValueError):
            labels("live")
        p, q, _s, u = case()
        with self.assertRaises(ValueError):
            entry(q, u, p.end, trial="mid_halfway")
        with self.assertRaises(ValueError):
            entry(q, u, p.end, wait=None)

    def test_signal_is_closed_and_active(self):
        p, _q, s, _u = case()
        for i, val in [(0, p.end), (5, 0), (4, np.nan)]:
            a = s.copy()
            a[i] = val
            with self.assertRaises(ValueError):
                price_plan(p, 110, a, 0.01, "edge", owner="system")
        self.assertIsNone(price_plan(p, 111, s, 0.01, "edge", owner="system"))

    def test_mirror_prices(self):
        for d in (-1, 1):
            for mode, level in [
                ("edge", 110.01),
                ("test_edge", 110.01),
                ("mid", 110.45),
            ]:
                p, q, _s, _u = case(d, mode)
                self.assertAlmostEqual(q.entry, level if d > 0 else 200 - level)
                self.assertEqual(
                    (q.stop, q.partial, q.target, q.expiry),
                    (p.stop, p.partial, p.target, p.expiry),
                )

    def test_no_backfill(self):
        p, q, _s, u = case()
        u[0, 1:5] = [110.6, 112, 110, 111.5]
        z, arm = outcome(p, q, u, "test_edge", 0.01, 90)
        self.assertEqual(arm, p.end + 60)
        self.assertFalse(z.hit)
        self.assertIsNone(entry(q, u, arm))

    def test_does_not_fill_at_touch_or_zero_volume(self):
        p, q, _s, u = case()
        u[0, 3] = q.entry
        u[1, 3] = 110
        u[1, 5] = 0
        self.assertFalse(outcome(p, q, u, "edge", 0.01, 90)[0].hit)
        self.assertIsNone(entry(q, u, q.end))

    def test_latency(self):
        p, q, _s, u = case()
        u[0, 3] = 110
        for mode, filled in [("edge", p.end), ("edge_lag", 0)]:
            self.assertEqual(outcome(p, q, u, mode, 0.01, 90)[0].hit, filled)

    def test_expired_confirmation(self):
        p, q, _s, u = case()
        u[-1, 1:5] = [111, 112, 110, 111.4]
        z, arm = outcome(p, q, u, "test_edge", 0.01, 90)
        self.assertEqual(arm, p.expiry)
        self.assertFalse(z.hit)
        with self.assertRaises(ValueError):
            entry(q, u, arm)

    def test_trigger_before_break_or_spent(self):
        p, q, _s, u = case()
        u[0, 2] = 121
        u[1, 3] = 110
        self.assertFalse(outcome(p, q, u, "edge", 0.01, 90)[0].hit)
        self.assertIsNone(entry(q, u, p.end))
        u[0, 1:5] = [110, 112, 109, 111.5]
        self.assertEqual(outcome(p, q, u, "test_edge", 0.01, 90)[0].reason, "broken")

    def test_ambiguous_stop_first(self):
        p, q, _s, u = case()
        u[0, 1:5] = [110.8, 125, 109.8, 111]
        e = entry(q, u, q.end)
        self.assertEqual(e["reason"], "stop")
        self.assertEqual(e["final_px"], p.stop)
        self.assertFalse(e["first"])
        self.assertEqual(e["ambiguous"], 1)

    def test_gap_under_stop(self):
        _p, q, _s, u = case()
        u[0, 1:5] = [109.5, 110, 109, 109.4]
        e = entry(q, u, q.end)
        self.assertEqual(
            (e["entry"], e["reason"], e["final_px"]), (q.entry, "gap_stop", 109.5)
        )

    def test_mirror_confirmation(self):
        for d in (1, -1):
            p, q, s, u = case(d)
            u[0, 1:5] = [110.6, 112, 110, 111.5]
            u[1, 1:5] = [111, 111.5, 110, 110.6]
            u[2, 1:5] = [110.6, 110.7, 109, 110.2]
            if d == -1:
                u[:, 1:5] = 200 - u[:, [1, 3, 2, 4]]
            z, arm = outcome(p, q, u, "test_edge", 0.01, 90)
            self.assertEqual((arm, z.hit), (p.end + 60, p.end + 60))
            self.assertEqual(
                (q.entry, arm, z.hit),
                expected(p, s, u, 0.01, 110 if d == 1 else 90, "test_edge"),
            )
            self.assertEqual(entry(q, u, arm)["entry_time"], z.hit)

    def test_protection_only_after_close(self):
        p, q, _s, u = case()
        u[0, 1:5] = [110.6, 111, 110, 110.8]
        u[1, 1:5] = [110.2, 110.3, 109.9, 110.2]
        e = entry(q, u, p.end, trial="mid_immediate")
        self.assertEqual(e["lock"], p.end + 60)
        self.assertEqual((e["reason"], e["final_px"]), ("gap_stop", 110.2))
        self.assertLess(e["stress_r"], 0)

    def test_malformed_and_missing_clocks(self):
        p, q, _s, u = case()
        u[1, 0] += 60
        with self.assertRaises(ValueError):
            outcome(p, q, u, "test_edge", 0.01, 90)
        with self.assertRaises(ValueError):
            outcome(p, q, u[:14], "test_edge", 0.01, 90)
