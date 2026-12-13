"""Paired long and short execution, timing, admission and accounting invariants."""

import unittest

from pair_guard import PAIRS, PairGuard, booked_level, levels
from pair_paths import manifest
from pair_review import attribution
from pair_side import without_direction
from pair_study import effects
from slice_guard import Reference
from test_pull import case
from test_slice import DIP, GREEN, RALLY, STOP, sample


def paired(prices, d=1, variant="pair_floor"):
    ref = Reference(case(d)[0].key)
    original = sample(prices, d, trial="runner", trace=ref)
    result = sample(prices, d, trial=variant, trace=ref)
    assert (
        original["entry_time"] == result["entry_time"]
        and original["exit_end"] >= result["exit_end"]
    )
    return result


class PairTest(unittest.TestCase):
    def test_manifest(self):
        manifest()

    def test_ticks(self):
        self.assertIsNone(levels(11.01, 11, 0.01, 1))
        self.assertIsNone(levels(10.99, 11, 0.01, -1))
        self.assertEqual(levels(11.03, 11, 0.01, 1), (11.02, 11))
        self.assertEqual(levels(10.97, 11, 0.01, -1), (10.98, 11))

    def test_invalid_levels(self):
        for m, b, h, d in [
            (1, 0, 0.1, 1),
            (1, 1, 0, -1),
            (1, 1, 0.1, True),
            (float("nan"), 1, 0.01, 1),
        ]:
            with self.assertRaises(ValueError):
                levels(m, b, h, d)
        with self.assertRaises(ValueError):
            booked_level(110, 111, 0, -1, 1, 0.01)

    def test_scopes(self):
        p = case(1)[0]
        for v in PAIRS:
            for owner, trace in (
                ("manual", Reference(p.key)),
                ("system", None),
                ("system", Reference("wrong")),
            ):
                with self.assertRaises(ValueError):
                    sample([GREEN, STOP], trial=v, owner=owner, trace=trace)
            with self.assertRaises(ValueError):
                sample([GREEN, STOP], trial=v, pause=16, trace=Reference(p.key))

    def test_gap_through_both(self):
        for d in (1, -1):
            x = paired([GREEN, STOP], d)
            self.assertEqual(x["reason"], "gap_stop")
            self.assertEqual(x["trim"], 0)
            self.assertAlmostEqual(x["final_px"], 111.2 if d == 1 else 88.8)
            self.assertLess(d * (x["final_px"] - x["stop"]), 0)

    def test_two_stops_same_bar(self):
        for d in (1, -1):
            x = paired([GREEN, DIP, STOP], d)
            self.assertEqual(x["reason"], "stop")
            self.assertEqual(x["entry_time"] + 60, x["trim"])
            self.assertEqual(x["trim"] + 60, x["exit_end"])
            self.assertGreater(d * (x["trim_px"] - x["final_px"]), 0)
            self.assertEqual(x["pair_base"], x["final_px"])
            self.assertEqual(x["first"], 0)

    def test_actual_cash_bound(self):
        for d in (1, -1):
            s = 100 + 2 * d
            for fee in (0, 0.02, -0.02):
                reserve = 0.003
                b = booked_level(100, s, fee, reserve, d, 0.01)
                cash = (
                    (d * (s - 100) - 0.0014 * (s + 100)) * 0.5 - max(0, fee) - reserve
                )
                final = cash + 0.5 * (d * (b - 100) - 0.0014 * (100 + b))
                self.assertGreaterEqual(final, cash / 2 - 1e-10)
                self.assertLess(final, cash / 2 + 0.0051)
                self.assertFalse(booked_level(100, 100 + 0.25 * d, 0, 0, d, 0.01))

    def test_booked_through_waits_for_next_open(self):
        for d in (1, -1):
            x = paired(
                [GREEN, (111.7, 111.75, 110.88, 111.05, 1000), STOP], d, "pair_booked"
            )
            self.assertTrue(x["booked_level"])
            self.assertEqual(x["exit_end"], x["slice_time"] + 120)
            self.assertEqual(x["reason"], "crossed_guard")
            self.assertAlmostEqual(x["final_px"], 111.2 if d == 1 else 88.8)

    def test_short_not_through_after_rounding(self):
        x = paired([GREEN, DIP, STOP], -1, "pair_booked")
        self.assertEqual(x["reason"], "stop")
        self.assertAlmostEqual(x["final_px"], 88.81)

    def test_unearned_credit(self):
        for d in (1, -1):
            x = paired(
                [GREEN, (111.1, 111.25, 111, 111.03, 10), STOP], d, "pair_booked"
            )
            self.assertTrue(x["slice_time"])
            self.assertFalse(x["booked_level"])

    def test_delayed_reject_through(self):
        for d in (1, -1):
            x = paired([GREEN, DIP, STOP], d, "pair_delay")
            self.assertEqual(x["slice_arm"], 0)
            self.assertEqual(x["discarded"], 1)
            self.assertEqual(x["final_px"], x["initial_stop"])

    def test_delayed_no_stale_reuse(self):
        x = paired([GREEN, (*GREEN[:4], 0), DIP, STOP], 1, "pair_delay")
        self.assertEqual(x["slice_arm"], 0)
        self.assertEqual(x["discarded"], 1)

    def test_delayed_only_previous_close(self):
        stable = (111.74, 111.92, 111.70, 111.87, 100)
        for d in (1, -1):
            x = paired([GREEN, stable, DIP, STOP], d, "pair_delay")
            self.assertEqual(x["slice_arm"], x["entry_time"] + 120)
            self.assertEqual(x["slice_log"][0][1] + 60, x["slice_arm"])
            self.assertEqual(x["trim"], x["slice_arm"])

    def test_tp_priority(self):
        for d in (1, -1):
            for rule in PAIRS:
                x = paired([GREEN, (120, 121, 119, 120, 1), RALLY], d, rule)
                self.assertTrue(x["first"])
                self.assertEqual(x["trim"], 0)

    def test_overlap(self):
        for d in (1, -1):
            x = paired([GREEN, (111.7, 122, 109, 110, 1)], d)
            self.assertTrue(x["ambiguous"])
            self.assertTrue(x["trim"])
            self.assertFalse(x["first"])
            self.assertEqual(x["reason"], "stop")

    def test_no_sale_before_profit(self):
        for d in (1, -1):
            x = paired([(111, 111.2, 110.9, 111.15, 10), STOP], d)
            self.assertEqual(x["slice_arm"], 0)
            self.assertEqual(x["initial_stop"], x["final_px"])

    def test_no_stale_clocks(self):
        p = case(1)[0]
        x = PairGuard("pair_floor", p, 0.01, 2.0)
        x.bar(p.end, 110, 10)
        with self.assertRaises(ValueError):
            x.close(p.end, 112, 111, 0, 111, 0, 0, 1, False, 110)
        with self.assertRaises(ValueError):
            x.bar(p.end, 109, 300)

    def test_direction_does_not_mutate(self):
        x = [{"side": -1, "location": 0.1}, {"side": 1, "location": 0.1}]
        y = without_direction(x, True)
        self.assertEqual(y[0], y[1])
        self.assertEqual(x[0]["side"], -1)

    def test_cannot_hide_displaced_fills(self):
        z = effects(
            ({"x": 1}, {"x": (1, -1)}), ({"x": 2, "y": 1}, {"x": (2, -2), "y": (1, -1)})
        )
        self.assertEqual(
            [z[k] for k in ("added_orders", "raised_orders", "worse", "larger")],
            [1, 1, 2, 1],
        )

    def test_no_green_vs_flip(self):
        a = attribution(
            [
                {"net": -1, "peak": 0},
                {"net": -0.7, "peak": 0.3},
                {"net": 0.5, "peak": 0.7},
            ]
        )
        self.assertEqual(a["never"], 1)
        self.assertEqual(a["perfect_peak_only"], 0)
        self.assertEqual(a["loss_after_peak"], -0.7)
