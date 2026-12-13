"""Adversarial fixtures for the time boundary, order state and mirror direction."""

import unittest
from dataclasses import replace

import numpy as np

from admit import CheckCapacity
from allocation import SplitPlan
from timing import propose, upgrade
from timing_inputs import hit
from timing_verify import cancel_stale, dec, verify_path
from window_order import Pending

T = 1800000000


def example(d=1):
    tag = "H1" if d == 1 else "L1"
    plan = SplitPlan(
        f"pa1/crypto/BTC/{T}/{tag}/{d}",
        "BTC",
        "crypto",
        tag,
        d,
        T,
        T + 900,
        100 + 3 * d,
        100 - 2 * d,
        100 + 14 * d,
        None,
        T,
        T - 28800,
        T - 14400,
        T,
        100 + 8 * d,
        True,
    )
    anchor = np.array([T - 14400, 100, 103, 97, 100 + d, 300, 0, 0], float)
    m = np.array([[T + i * 60, 100, 101, 99, 100, 2000] for i in range(-15, 0)], float)
    m[-1, 4] += d
    return plan, anchor, m


def trial(p, a, m):
    return propose(p, a, m, 0.01, owner="system")[0]


class Timing(unittest.TestCase):
    def test_mirror(self):
        for d in (-1, 1):
            p, a, m = example(d)
            picks = trial(p, a, m)
            q = replace(p, entry=100 + 1.01 * d)
            self.assertEqual(
                picks, dict(focus=p, filter=p, fifteen=q, five=q, hybrid=q)
            )
            self.assertTrue(upgrade(p, q))
            self.assertFalse(upgrade(p, p))
            self.assertFalse(upgrade(p, replace(q, stop=p.stop - d)))

    def test_wrong_owner(self):
        for name in ("unknown", "manual", "mixed", None, ""):
            with self.assertRaises(ValueError):
                propose(*example(), 0.01, owner=name)

    def test_partial_minutes(self):
        p, a, m = example()
        for x in (m[:-1], m[1:], m[::-1], np.vstack((m, m[-1]))):
            with self.assertRaises(ValueError):
                trial(p, a, x)
        m[-1, 0] = T
        with self.assertRaises(ValueError):
            trial(p, a, m)

    def test_fresh_anchor(self):
        p, a, m = example()
        a[0] = T
        with self.assertRaises(ValueError):
            trial(p, a, m)
        a[0] = p.extreme_end
        a[4] = a[1]
        self.assertEqual(trial(p, a, m), dict(focus=p, hybrid=p))

    def test_no_volume(self):
        p, a, m = example()
        m[0, -1] = 0
        self.assertEqual(trial(p, a, m), dict(focus=p, hybrid=p))
        m[0, -1] = -1
        with self.assertRaises(ValueError):
            trial(p, a, m)

    def test_invalid_bars(self):
        for j, value in [(2, 99), (3, 101), (4, np.nan), (5, np.inf)]:
            p, a, m = example()
            m[-1, j] = value
            with self.assertRaises(ValueError):
                trial(p, a, m)

    def test_weak_close(self):
        p, a, m = example()
        m[9, 4] = 101
        self.assertNotIn("filter", trial(p, a, m))
        m[9, 4] = 100
        m[8, 2] = 103
        self.assertNotIn("five", trial(p, a, m))

    def test_timeframe_extremes(self):
        p, a, m = example()
        m[0, 2] = 103
        picks = trial(p, a, m)
        self.assertNotIn("fifteen", picks)
        self.assertIn("five", picks)
        m[-1, 2] = 103
        m[-1, 4] = 102
        self.assertNotIn("five", trial(p, a, m))

    def test_too_near_stop(self):
        p, a, m = example()
        p = replace(p, stop=100.5)
        self.assertNotIn("five", trial(p, a, m))

    def test_hit_and_gap(self):
        p, a, m = example()
        q = trial(p, a, m)["five"]
        future = np.array(
            [[T, 100, 104, 98, 103, 0], [T + 60, 104, 105, 97, 103, 1000]]
        )
        self.assertEqual(hit(q, future), T + 60)
        state = Pending("trigger", T + 120, 50.0, 0, T + 60, T + 60)
        from collections import Counter

        counts = Counter()
        verify_path(q, dec(".01"), future, state, None, counts)
        self.assertEqual(counts["gap"], 1)

    def test_cancel_race(self):
        p, a, m = example()
        for offset in (0, 60, 120, 300):
            z = Pending("trigger", T + offset + 60, 50.0, 0, T + offset, T)
            result = cancel_stale({p.key: p}, {p.key: z})[p.key]
            if offset < 120:
                self.assertEqual(result, z)
            else:
                self.assertEqual(result.release, p.expiry)
                self.assertEqual((result.reason, result.hit), ("invalid", 0))

    def test_independent_readings(self):
        p, a, m = example()
        q = trial(p, a, m)["five"]
        windows = {p.key: np.vstack((m, [T, 100, 102, 99, 100, 2000]))}
        for plan, expected in ((p, False), (q, True), (p, False)):
            from entry_queue import trial_delay

            delay = trial_delay(windows)
            self.assertIsInstance(delay, CheckCapacity)
            self.assertEqual(delay.read(plan, T + 60)[0], expected)
