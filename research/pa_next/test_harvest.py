import unittest
from types import SimpleNamespace

import numpy as np

from harvest import Scale, apply, exit_at, impulse
from harvest_attribution import parts


def scale(mode="dual", side=1):
    return Scale(mode, side, 100.0, 100.0, 2.0, 0.01, owner="system")


class Conditions(unittest.TestCase):
    def test_close_signal_next_print(self):
        for d in (-1, 1):
            m = scale(side=d)
            m.open(60, 100.0)
            m.observe(120, 100 + d, 0, 0)
            self.assertIsNone(m.sale)
            self.assertIsNone(m.barrier)
            # An adverse reversal does not cancel the instruction to reduce.
            m.open(300, 100.0 - d)
            self.assertEqual(
                (m.sale.signal, m.sale.at, m.sale.kind, m.sale.price),
                (120, 300, "profit", 100 - d),
            )
            m.observe(360, 100.0, 0, 0)
            self.assertTrue(m.force)
            self.assertEqual(
                exit_at(d, 100.0 - d, 100.0 - d, m.barrier, m.force, None),
                ("crossed_guard", 100.0 - d),
            )

    def test_paid_and_reserve(self):
        for d in (-1, 1):
            for paid, reserve in [(0.4, 0), (0, 0.4)]:
                m = scale(side=d)
                m.observe(60, 100 + d, paid, reserve)
                self.assertIsNone(m.pending)
            m = scale(side=d)
            m.observe(60, 100 + d * 0.5, -1.0, 0.0)
            self.assertIsNone(m.pending)
            m.observe(120, 100 + d, -1.0, 0.0)
            m.open(120, 100 + d)
            m.observe(180, 100 + 1.5 * d, 0.0, 0.0)
            first = m.barrier
            self.assertFalse(m.force)
            m.observe(240, 100 + 1.5 * d, 0.02, 0.03)
            self.assertGreater((m.barrier - first) * d, 0)
            level = m.barrier
            m.observe(300, 100 + 2 * d, 0, 0)
            self.assertEqual(level, m.barrier)
            self.assertAlmostEqual(
                d * (level - 100) - 0.0019 * (100 + level), 0.15, delta=0.011
            )
            self.assertEqual(m.sale.at, 120)

    def test_cut_waits_for_net_recovery(self):
        for d in (-1, 1):
            m = scale(side=d)
            m.observe(60, 100 - d, 0, 0)
            self.assertEqual(m.pending, ("loss", 60))
            m.open(60, 100 - d)
            m.observe(120, 100 + d, 0, 0)
            self.assertIsNone(m.barrier)
            m.observe(180, 100 + 2.2 * d, 0, 0)
            self.assertIsNotNone(m.barrier)
            self.assertFalse(m.force)
            self.assertGreater(d * (m.barrier - 100), 1.7)
            self.assertEqual(
                exit_at(d, 100 + d, 100, m.barrier, False, None), ("gap_stop", 100 + d)
            )

    def test_one_half_only(self):
        m = scale("patient")
        m.observe(60, 101, 0, 0)
        m.open(60, 101)
        m.observe(120, 99, 0, 0)
        m.open(120, 98)
        self.assertIsNone(m.barrier)
        self.assertEqual(m.sale.at, 60)
        m = scale("cut")
        m.observe(60, 120, 0, 0)
        self.assertIsNone(m.pending)
        m = scale("collect")
        m.observe(60, 95, 0, 0)
        self.assertIsNone(m.pending)

    def test_priority(self):
        self.assertEqual(exit_at(1, 100, 95, 98, False, ("stop", 99)), ("stop", 99))
        self.assertEqual(
            exit_at(-1, 100, 103, 102, False, ("target", 90)), ("stop", 102)
        )
        self.assertEqual(exit_at(1, 95, 95, 98, False, ("time", 95)), ("time", 95))

    def test_unknown_owner_and_clock(self):
        for owner in ("manual", "unknown", "mixed"):
            with self.assertRaises(ValueError):
                Scale("dual", 1, 1, 1, 0.5, 0.01, owner=owner)
        with self.assertRaises(ValueError):
            scale("wrong")
        with self.assertRaises(ValueError):
            scale(side=True)
        m = scale()
        m.observe(120, 101, 0, 0)
        with self.assertRaises(ValueError):
            m.open(60, 101)
        with self.assertRaises(ValueError):
            m.observe(120, 101, 0, 0)
        with self.assertRaises(ValueError):
            m.open(120, float("nan"))


class Case(unittest.TestCase):
    def test_both_directions(self):
        b = np.array(
            [
                [60, 98, 100, 97, 99, 1, 1],
                [120, 100, 102, 99, 101, 1, 2],
                [180, 101, 104, 100, 103, 1, 3],
            ],
            float,
        )
        for d in (1, -1):
            p = SimpleNamespace(side=d, end=240, extreme_end=180)
            v = b.copy()
            if d < 0:
                v[:, 1:5] = 200 - v[:, [1, 3, 2, 4]]
            self.assertTrue(impulse(p, v))
            v[1, 4] = 100.0
            self.assertFalse(impulse(p, v))
            with self.assertRaises(ValueError):
                impulse(p, v[:2])

    def test_prefix_same_no_missing_print_credit(self):
        p = SimpleNamespace(
            side=1, end=60, key="x", entry=100.0, stop=98.0, partial=110.0
        )
        ref = dict(
            key="x",
            side=1,
            market="crypto",
            symbol="x",
            family="first",
            reserved=0,
            fresh=0,
            signal=60,
            setup="H1",
            entry_time=60,
            entry=100.0,
            initial_stop=98.0,
            stop=98.0,
            target=120.0,
            unit=2.0,
            turnover=100,
            exit_end=360,
            first=0,
            trim=0,
            reason="stop",
            final_px=98.0,
            net_r=-1,
        )
        tape = np.array(
            [
                (60, 100, 101, 99, 101, 2),
                (120, 101, 101, 101, 101, 0),
                (180, 101.1, 102, 100, 101, 1),
                (240, 100.1, 101, 99.5, 100.6, 3),
                (300, 100, 101, 97, 98, 2),
            ],
            float,
        )
        f = np.empty((0, 2))
        one = apply(p, ref, tape, f, 0.01, "dual", owner="system")
        self.assertEqual(
            (
                one["decision"],
                one["first"],
                one["half"],
                one["exit_end"],
                one["reason"],
            ),
            (120, 180, 101.1, 300, "gap_stop"),
        )
        changed = dict(
            ref, exit_end=420, reason="target", final_px=120.0, net_r=10, first=300
        )
        self.assertEqual(
            one, apply(p, changed, tape[:-1], f, 0.01, "dual", owner="system")
        )
        with self.assertRaises(ValueError):
            apply(p, ref, tape, f, 0.01, "dual", owner="manual")

    def test_split_and_carry(self):
        a = np.array(
            [
                [60, 100.0, 150, 90, 102, 1],
                [120, 102, 104, 100, 103, 1],
                [180, 99, 100, 97, 98, 1],
            ]
        )
        f = np.array([[120, 0.01], [180, 0.02]])
        e = dict(
            entry_time=60,
            exit_end=240,
            entry=100.0,
            side=1,
            first=120,
            half=102.0,
            trim=0,
            final_px=98.0,
            unit=1.0,
            gross_r=0.0,
            cost_r=0.14,
            carry_r=2.01,
        )
        r = parts(e, 1, 14, a, f)
        self.assertAlmostEqual(r["first"], (2 - 1.02 - 0.0014 * 202) / 2)
        self.assertAlmostEqual(r["runner"], (-2 - 1.02 - 1.98 - 0.0014 * 198) / 2)
        self.assertAlmostEqual(r["best_open"], -2.01 - 0.28)
        self.assertAlmostEqual(r["best_extreme"], r["best_open"] + 1 - 0.0014)
