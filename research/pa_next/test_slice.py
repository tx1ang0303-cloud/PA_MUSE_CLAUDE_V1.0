"""Mirrored long/short adversarial paths for PA49 paper execution."""

import unittest

import numpy as np

from minute import walk
from slice_guard import Reference, Slice
from slice_study import check_protocol
from test_pull import case


def sample(
    prices, d=1, trial="slice_flat", owner="system", trace=None, pause=15, rates=None
):
    p = case(d)[0]
    bars = np.array(
        [
            [p.end + 60 * i, op, h, l, c, v]
            if d == 1
            else [p.end + 60 * i, 200 - op, 200 - l, 200 - h, 200 - c, v]
            for i, (op, h, l, c, v) in enumerate(prices)
        ],
        float,
    )
    return walk(
        p,
        p.partial,
        0.01,
        bars,
        rates or {},
        "swing",
        owner=owner,
        order="capped",
        hours=72,
        funding_guard=True,
        premise=110 if d == 1 else 90,
        stage_rule="reserve",
        overlay="staged",
        not_before=p.end,
        wait_minutes=pause,
        take_bounce=True,
        trial=trial,
        trace=trace,
    )


GREEN = (111, 111.9, 110.85, 111.73, 1000)
DIP = (111.7, 111.75, 111.1, 111.2, 1000)
STOP = (111.2, 111.23, 109, 109.5, 1000)
UP = (111.5, 122, 111.43, 121, 1000)
RALLY = (121, 131, 120, 130, 1000)


class TestSlice(unittest.TestCase):
    def test_protocol(self):
        check_protocol()

    def test_no_same_bar_and_only_one_half(self):
        for d in (1, -1):
            x = sample([GREEN, DIP, STOP], d)
            self.assertEqual(x["slice_time"], x["entry_time"] + 60)
            self.assertEqual(x["trim"], x["slice_time"])
            self.assertEqual(x["slice_px"], x["slice_stop"])
            self.assertEqual(x["first"], 0)
            self.assertEqual(x["reason"], "stop")
            self.assertEqual(x["final_px"], x["initial_stop"])

    def test_no_early_sale_when_never_green(self):
        for d in (1, -1):
            x = sample([(111, 111.2, 110.8, 111.1, 100), STOP], d)
            self.assertEqual(x["slice_arm"], 0)
            self.assertEqual(x["trim"], 0)

    def test_stop_and_target_overlap(self):
        for d in (1, -1):
            x = sample([GREEN, (111.7, 123, 109, 111, 1)], d)
            self.assertTrue(x["ambiguous"])
            self.assertEqual(x["first"], 0)
            self.assertEqual(x["reason"], "stop")
            self.assertEqual(x["trim"], x["entry_time"] + 60)

    def test_gap_stops_all_first(self):
        for d in (1, -1):
            x = sample([GREEN, (109, 112, 108, 109, 100)], d)
            self.assertEqual(x["trim"], 0)
            self.assertEqual(x["reason"], "gap_stop")
            self.assertEqual(x["final_px"], 109 if d == 1 else 91)

    def test_gap_across_protective_half(self):
        for d in (1, -1):
            x = sample([GREEN, (111, 111.2, 110.9, 111.1, 100), STOP], d)
            self.assertEqual(x["slice_px"], 111 if d == 1 else 89)
            self.assertLess(d * (x["slice_px"] - x["slice_stop"]), 0)

    def test_prevent_duplicate_tp1(self):
        for d in (1, -1):
            x = sample([GREEN, DIP, UP, RALLY], d)
            self.assertTrue(x["slice_time"])
            self.assertTrue(x["milestone"])
            self.assertFalse(x["first"])
            self.assertEqual(x["trim"], x["entry_time"] + 60)
            self.assertAlmostEqual(
                x["gross_r"] * x["unit"],
                d * ((x["trim_px"] + x["final_px"]) / 2 - x["entry"]),
            )

    def test_regular_first(self):
        for d in (1, -1):
            x = sample([GREEN, UP, RALLY], d)
            self.assertTrue(x["first"])
            self.assertEqual(x["trim"], 0)
            self.assertEqual(x["slice_time"], 0)

    def test_opening_target_beats_later_reversal(self):
        x = sample([GREEN, (120, 120, 109, 115, 100)])
        self.assertTrue(x["first"])
        self.assertEqual(x["trim"], 0)

    def test_zero_volume_no_arm_or_fill(self):
        zero = (111, 118, 101, 112, 0)
        x = sample([zero, GREEN, zero, DIP, STOP])
        self.assertEqual(x["slice_time"], x["entry_time"] + 120)
        self.assertEqual(x["slice_arm"], x["entry_time"] + 60)

    def test_tick_buffered(self):
        for d in (1, -1):
            a = sample([GREEN, DIP, STOP], d)
            b = sample([GREEN, DIP, STOP], d, trial="slice_buffer")
            self.assertGreater(d * (b["slice_stop"] - a["slice_stop"]), 0)
            for x, fee, slip in ((a, 0.0014, 0), (b, 0.0019, 0.0005)):
                px = x["slice_stop"]
                self.assertAlmostEqual(px * 100, round(px * 100))
                net = (
                    d * (px - x["entry"])
                    - fee * (px + x["entry"])
                    - case(d)[0].entry * slip
                )
                self.assertGreaterEqual(net, -1e-10)
                self.assertLess(net, 0.0101)

    def test_funding_before_half_exit(self):
        for d in (1, -1):
            x = sample(
                [GREEN, DIP, STOP],
                d,
                rates={
                    case(d)[0].end + 60: d * 0.0001,
                    case(d)[0].end + 120: d * 0.0002,
                },
            )
            op1, op2 = (111.7, 111.2) if d == 1 else (88.3, 88.8)
            self.assertAlmostEqual(x["carry_r"] * x["unit"], 0.0001 * (op1 + op2))

    def test_stronger_stop_takes_priority(self):
        for d in (1, -1):
            x = sample([(111, 113, 110.9, 112.8, 1000), STOP], d, trial="slice_step")
            self.assertTrue(x["slice_step"])
            self.assertFalse(x["trim"])

    def test_mirror_is_time_and_phase_specific(self):
        p = case()[0]
        tape = Reference(p.key)
        tape.record_open(p.end, 110)
        tape.append((p.end + 60, 1, 110, 111))
        tape.record_open(p.end + 60, 111.2)
        self.assertEqual(tape.tighten(True, p.end, 1, 109.89), 110)
        self.assertEqual(tape.tighten(False, p.end + 60, 1, 109.89), 111)
        self.assertEqual(tape.tighten(True, p.end + 60, 1, 111.3), 111.3)
        with self.assertRaises(ValueError):
            tape.tighten(True, p.end + 120, 1, 110)
        with self.assertRaises(ValueError):
            tape.record_open(p.end, 109)

    def test_mirror_never_reads_future_ticks(self):
        for d in (1, -1):
            for label in ("slice_sync", "slice_sync_buffer"):
                trace = Reference(case(d)[0].key)
                raw = [GREEN, DIP, STOP]
                old = sample(raw, d, "runner", trace=trace)
                new = sample(raw, d, label, trace=trace)
                trace.closed[old["exit_end"] + 600] = 1e8
                trace.opened[old["exit_end"] + 600] = 1e8
                self.assertEqual(sample(raw, d, label, trace=trace), new)
                self.assertLessEqual(new["exit_end"], old["exit_end"])

    def test_no_manual_or_unbounded(self):
        for owner in ("manual", "mixed", "unknown", ""):
            with self.assertRaises(ValueError):
                sample([GREEN, STOP], owner=owner)
        with self.assertRaises(ValueError):
            sample([GREEN, STOP], pause=30)
        for bad in ("slice_sync", "slice_unknown"):
            with self.assertRaises(ValueError):
                sample([GREEN, STOP], trial=bad)
        with self.assertRaises(ValueError):
            sample([GREEN, STOP], trial="slice_sync", trace=Reference("other"))

    def test_no_second_cut(self):
        p = case()[0]
        s = Slice("slice_flat", p, 0.01, 1)
        s.bar(p.end, 110.5, 100)
        s.close(p.end + 60, 112, 111, 0, 111, 0, 0, 1.0, False, 110)
        s.bar(p.end + 60, 111.1, 100)
        self.assertTrue(s.reduce(p.end + 60, 111.7, 111.1, 110))
        with self.assertRaises(ValueError):
            s.reduce(p.end + 60, 111.7, 111.1, 110)
