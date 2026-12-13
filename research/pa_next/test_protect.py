"""Symmetric and adversarial checks for the optional paper overlay."""

import unittest

from bar_protection import TRIALS, Protection
from minute import walk
from protect_review import cushion
from protect_study import cap_request
from test_timing import T, example


def run(d, trial, rows, owner="system"):
    p = example(d)[0]
    data = []
    for i, (op, h, l, c) in enumerate(rows):
        if d < 0:
            op, h, l, c = 200 - op, 200 - l, 200 - h, 200 - c
        data.append((T + 60 * i, op, h, l, c, 1000))
    return walk(
        p,
        p.partial,
        0.01,
        data,
        {},
        "swing",
        owner=owner,
        order="capped",
        hours=72,
        funding_guard=True,
        premise=100,
        stage_rule="reserve",
        overlay="staged",
        not_before=T,
        wait_minutes=15,
        take_bounce=True,
        trial=trial,
    )


class Checks(unittest.TestCase):
    def test_manual_no_trial(self):
        for trial in TRIALS:
            with self.assertRaises(ValueError):
                run(1, trial, [], "manual")
        with self.assertRaises(ValueError):
            run(1, "undefined", [])

    def test_protected_next_minute_only(self):
        for d in (-1, 1):
            x = run(d, "bar_floor", [(103, 105, 102, 104), (102, 103, 100, 101)])
            self.assertEqual(x["flat_at"], T + 60)
            self.assertEqual(x["exit_end"], T + 120)
            self.assertEqual(x["reason"], "gap_stop")
            self.assertLess(x["net_r"], 0)
            self.assertEqual(x["final_px"], 100 + 2 * d)

    def test_intraminute_stop_first(self):
        for d in (-1, 1):
            for m in TRIALS:
                x = run(d, m, [(103, 119, 96, 118)])
                self.assertEqual(x["reason"], "stop")
                self.assertEqual(x["first"], 0)
                self.assertEqual(x["changed"], 0)

    def test_real_half_and_mirror(self):
        for d in (-1, 1):
            x = run(
                d,
                "runner",
                [(103, 106, 102, 105), (105, 109, 103, 108), (107, 116, 106, 115)],
            )
            self.assertEqual(x["first"], T + 60)
            self.assertEqual(x["runner_at"], T + 120)
            self.assertEqual(x["flat_at"], T + 120)
            self.assertEqual(x["trim"], 0)
            self.assertGreater(x["runner_high"], 0)
            self.assertGreater(x["stress_r"], 0)

    def test_no_volume_invalidates_bar(self):
        for gap in (True, False):
            z = Protection("bar_only", T, 1, 14.0, 0.01)
            for i in range(15):
                if i == 3 and gap:
                    continue
                z.bar(T + i * 60, 13.204, int(i != 3))
            self.assertEqual(
                z.close(T + 900, 14.0, 14.0, 0.0, 14.0, 0.0, 0.0, 1.0, False, 13.0),
                13.0,
            )
            self.assertEqual(z.at_bar, 0)

    def test_historical_grid_and_causal_bar(self):
        for d, price in [(1, 13.19), (-1, 14.81)]:
            z = Protection("bar_only", T, d, 14.0, 0.01)
            stop = 14 - d
            for i in range(15):
                z.bar(T + i * 60, 14 - 0.796 * d, 1)
                stop = z.close(
                    T + (i + 1) * 60, 14.0, 14.0, 0.0, 14.0, 0.0, 0.0, 1.0, False, stop
                )
                self.assertAlmostEqual(stop, price if i == 14 else 14 - d)
            self.assertEqual(z.at_bar, T + 900)

    def test_skip_strong_entry_close(self):
        for d in (-1, 1):
            z = Protection("weak_runner", T, d, 14.0, 0.01)
            for i in range(15):
                z.bar(T + 60 * i, 14.0 - 0.7 * d, 100)
            self.assertEqual(
                z.close(
                    T + 900, 14.0 + d, 14.0, 0.0, 14.0, 0.0, 0.0, 1.0, False, 14.0 - d
                ),
                14.0 - d,
            )
            self.assertEqual((z.flat, z.at_bar), (0, 0))

    def test_defensive_half_not_a_tp(self):
        for d in (-1, 1):
            z = Protection("runner", T, d, 100.0, 0.01)
            z.bar(T, 100.0 - 2 * d, 1)
            stop = z.close(
                T + 60,
                100.0 + 0.6 * d,
                100.0,
                -0.5,
                150.0 - 0.5 * d,
                0.0,
                0.0,
                0.5,
                False,
                100.0 - 2 * d,
            )
            self.assertEqual(z.flat, 0)
            z.bar(T + 60, 100.0, 1)
            v = z.close(
                T + 120,
                100.0 + 3 * d,
                100.0,
                -0.5,
                150.0 - 0.5 * d,
                0.03,
                0.01,
                0.5,
                False,
                stop,
            )
            self.assertEqual(z.runner, 0)
            self.assertEqual(z.flat, T + 120)
            net = (
                -0.5
                + 0.5 * d * (v - 100.0)
                - 0.0019 * (150.0 - 0.5 * d + 0.5 * v)
                - 0.03
                - 0.01
                - 0.025
            )
            self.assertGreaterEqual(net, -1e-10)
            self.assertLess(net, 0.006)

    def test_no_duplicate_or_untraded_signal(self):
        z = Protection("early", T, 1, 100.0, 0.01)
        z.bar(T, 99, 0)
        with self.assertRaises(ValueError):
            z.close(T + 60, 100, 100, 0, 100, 0, 0, 1, False, 95)
        with self.assertRaises(ValueError):
            z.bar(T, 99, 1)
        z.bar(T + 60, 99, 1)
        stop = z.close(T + 120, 100.35, 100, 0, 100, 0, 0, 1, False, 95)
        self.assertEqual((z.early, z.flat), (T + 120, 0))
        self.assertGreater(stop, 100.28)
        with self.assertRaises(ValueError):
            z.close(T + 120, 102, 100, 0, 100, 0, 0, 1, False, 95)

    def test_one_way_and_charges(self):
        for d in (-1, 1):
            for mode in TRIALS:
                z = Protection(mode, T, d, 100.0, 0.01)
                stop = 100 - 3 * d
                for i in range(20):
                    z.bar(T + 60 * i, 100 - d, 1)
                    new = z.close(
                        T + 60 * (i + 1),
                        100 + d * (2 + i % 3),
                        100.0,
                        0.0,
                        100.0,
                        0.1 * (i % 2),
                        0.02,
                        1.0,
                        False,
                        stop,
                    )
                    self.assertGreaterEqual((new - stop) * d, 0)
                    stop = new

    def test_cap_has_no_result_field(self):
        p = example()[0]
        self.assertEqual(cap_request(p, 200.0, None), 0.0)
        self.assertAlmostEqual(cap_request(p, 200.0, (T, 10.0, 2.0)), 10.0)
        self.assertEqual(cap_request(p, 4.0, (T, 10.0, 2.0)), 4.0)
        for bad in (
            (T + 60, 10.0, 2.0),
            (T, -1.0, 2.0),
            (T, 10.0, 0.0),
            (T, float("nan"), 2.0),
        ):
            with self.assertRaises(ValueError):
                cap_request(p, 100.0, bad)

    def test_stress_ignores_credit(self):
        for d in (-1, 1):
            a = []
            for funding in (0.0, -3.0):
                z = Protection("floor_only", T, d, 100.0, 0.01)
                z.bar(T, 100.0, 1)
                a.append(
                    z.close(
                        T + 60,
                        100.0 + d,
                        100.0,
                        0.0,
                        100.0,
                        funding,
                        0.01,
                        1.0,
                        False,
                        100.0 - d,
                    )
                )
            self.assertEqual(a[0], a[1])

    def test_margin_pressure(self):
        for d in (-1, 1):
            low, buffer = cushion(100.0, 100.0 - 2 * d, 1.0, d, 5)
            high, debit = cushion(100.0, 100.0 - 2 * d, 1.0, d, 25)
            self.assertAlmostEqual(low - buffer, high - debit)
            self.assertGreater(buffer, 0.0)
            self.assertLess(debit, 0.0)
            with self.assertRaises(ValueError):
                cushion(100.0, 100.0 + d, 1.0, d, 5)
