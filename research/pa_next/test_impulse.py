import unittest
from dataclasses import replace

import numpy as np

from admit import CheckCapacity
from allocation import quality
from entry_queue import Arrivals
from entry_study import starts
from impulse import assess, bound, priority
from impulse_verify import reconstruct, split, window
from test_timing import T, example


def pattern(side=1):
    p = example(side)[0]
    p = replace(p, wave_start=T - 20 * 14400)
    a = np.array(
        [[p.wave_start + i * 14400, 98, 99, 97, 98, 1000, i, 0] for i in range(21)],
        float,
    )
    a[18, 1:5] = [98, 100, 97, 99]
    a[19, 1:5] = [99, 108, 98, 107]
    a[20, 1:5] = [104, 106, 101, 102]
    if side == -1:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    return p, a


def another(p, s, **changes):
    return replace(p, key=p.key.replace("/BTC/", f"/{s}/"), symbol=s, **changes)


class ImpulseTests(unittest.TestCase):
    def test_long_and_short(self):
        for d in (1, -1):
            p, z = pattern(d)
            r = assess(p, z)
            self.assertTrue(r.gap and r.thrust and r.allow("impulse"))
            self.assertEqual(r.turns, ())
            for k, v in reconstruct(p, z).items():
                self.assertEqual(str(v), str(r.export()[k]))

    def test_boundary_gap(self):
        for d in (1, -1):
            p, z = pattern(d)
            z[20, 3 if d == 1 else 2] = 100
            r = assess(p, z)
            self.assertFalse(r.gap)
            self.assertTrue(r.allow("impulse"))

    def test_two_turns(self):
        for d in (1, -1):
            p, z = pattern(d)
            for i, v in [(2, 101), (7, 102)]:
                z[i, 2 if d == 1 else 3] = 100 + d * (v - 100)
                z[i + 1, 3 if d == 1 else 2] = 100 - 4 * d
            r = assess(p, z)
            self.assertEqual(r.turns, (int(z[3, 0]), int(z[8, 0])))
            self.assertTrue(r.thrust)
            self.assertFalse(r.allow("impulse"))

    def test_lower_high_requires_lower_low(self):
        p, z = pattern()
        z[3, 2] = 101
        r = assess(p, z)
        self.assertEqual(r.turns, ())

    def test_repeated_pullback_counts_once(self):
        p, z = pattern()
        z[3, 2] = 101
        z[4, 3] = 96
        z[5, 1:5] = [97, 98, 95, 96]
        self.assertEqual(assess(p, z).turns, (int(z[4, 0]),))

    def test_no_intrabar_turn(self):
        p, z = pattern()
        z[3, 2:4] = [101, 95]
        self.assertEqual(assess(p, z).turns, ())

    def test_equal_close_weak(self):
        p, z = pattern()
        z[18, 4] = 98
        z[20, 3] = 99
        self.assertFalse(assess(p, z).allow("impulse"))

    def test_equal_midpoint_allowed(self):
        p, z = pattern()
        z[19, 4] = 103
        self.assertTrue(assess(p, z).thrust)

    def test_invalid_frames(self):
        p, z = pattern()
        for a in [z[:-1], np.vstack([z, z[-1]]), z[1:]]:
            with self.assertRaises(ValueError):
                assess(p, a)
        for j, v in [(5, 0), (1, np.nan), (2, 96), (6, 0), (3, 0)]:
            a = z.copy()
            a[15, j] = v
            with self.assertRaises(ValueError):
                assess(p, a)

    def test_reject_late_clock(self):
        p, z = pattern()
        with self.assertRaises(ValueError):
            assess(replace(p, known_at=T + 900), z)
        with self.assertRaises(ValueError):
            assess(replace(p, wave_start=T), z)

    def test_bound_in_queue(self):
        p, z = pattern()
        grade = assess(p, z)
        q = replace(p, entry=102)
        with self.assertRaises(ValueError):
            bound(q, {p.key: grade})
        trial = Arrivals(
            1, {p.key: q}, CheckCapacity([], None), {p.key: grade}, gate="impulse"
        )
        with self.assertRaises(ValueError):
            trial(T, [q], [], 500, {}, None, {}, {})

    def test_priority_preserves_plan(self):
        p, z = pattern()
        q = another(p, "ETH", entry=102)
        tie = another(p, "AVA")
        weak = z.copy()
        weak[18, 4] = 98
        weak[20, 3] = 99
        book = {x.key: assess(x, z if x != q else weak) for x in (p, q, tie)}
        self.assertGreater(quality(q), quality(p))
        self.assertEqual(priority([p, q, tie], book), [tie, p, q])
        with self.assertRaises(ValueError):
            priority([p], {})

    def test_calendar(self):
        from bridge_sources import END, START

        t = starts(True, True)
        self.assertEqual((len(t), t[0], END - t[-1]), (12, START, 30 * 86400))
        with self.assertRaises(ValueError):
            starts(False, True)

    def test_first_positive_net_and_funding(self):
        r = dict(
            key="k",
            symbol="BTC",
            market="crypto",
            entry=100,
            entry_time=T,
            exit_end=T + 120,
            first=0,
            trim=0,
            qty=1,
            side=1,
            initial_stop=98,
            stop=98,
            final_px=98,
            net=-2 - 0.001 * 100 - 198 * 0.0014,
        )
        a = np.array([[T, 100, 102, 99, 101, 1000], [T + 60, 100, 101, 98, 98, 1000]])
        f = np.array([[T, 0.9], [T + 60, 0.001], [T + 120, 0.9]])
        result = window(r, a, f, 1)
        self.assertEqual(result["category"], "reversed")
        self.assertAlmostEqual(result["peak"], 1 - 201 * 0.0014)
        self.assertAlmostEqual(split([result])["flat_if_reversed"], 0)
        a = a.astype(float)
        a[0, 4] = 100.1
        self.assertEqual(window(r, a, f, 1)["category"], "never")

    def test_half_then_target_short(self):
        r = dict(
            key="k",
            symbol="BTC",
            market="crypto",
            entry=100,
            entry_time=T,
            exit_end=T + 120,
            first=T,
            half=99,
            trim=0,
            qty=2,
            side=-1,
            initial_stop=103,
            stop=100,
            final_px=98,
            net=3 - 397 * 0.0014,
        )
        a = np.array([[T, 100, 101, 99, 99, 100], [T + 60, 99, 99, 98, 98, 100]])
        result = window(r, a, np.empty((0, 2)), 1)
        self.assertEqual((result["stage"], result["category"]), ("target", "win"))
        self.assertAlmostEqual(result["gross"], 3)
