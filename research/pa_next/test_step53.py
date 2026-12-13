"""Synthetic, symmetric paths with clear activation and trade ownership."""

import unittest
from decimal import Decimal as D
from types import SimpleNamespace

import numpy as np

from minute import walk
from step_check import collateral, protection, round_signed
from step_guard import Sequence, StepGuard
from step_paths import frozen
from step_study import eligible, origin


class PriceSequence(unittest.TestCase):
    def setUp(self):
        self.seq = Sequence()
        self.seq.ingest(60, 100, 102, 99, 101)

    def test_wait_for_dip(self):
        self.assertIsNone(self.seq.ingest(120, 101, 103, 100, 102))

    def test_need_new_low(self):
        self.seq.ingest(120, 101, 103, 99, 100)
        self.assertIsNone(self.seq.ingest(180, 100, 105, 100, 104))

    def test_same_close(self):
        self.seq.ingest(120, 101, 103, 98, 101)
        self.assertIsNone(self.seq.ingest(180, 100, 105, 100, 104))

    def test_between(self):
        self.seq.ingest(120, 101, 103, 98, 100)
        self.assertIsNone(self.seq.ingest(180, 100, 106, 97, 103))
        self.assertEqual(self.seq.ingest(240, 100, 108, 99, 107), 97)

    def test_inside(self):
        self.seq.ingest(120, 101, 103, 98, 100)
        self.assertIsNone(self.seq.ingest(180, 105, 106, 97, 104))

    def test_gap(self):
        self.seq.ingest(120, 101, 103, 98, 100)
        self.assertIsNone(self.seq.ingest(240, 100, 109, 99, 107))

    def test_two_cycles(self):
        for i in (0, 1):
            self.seq.ingest(120 + i * 120, 101, 103, 98 - i, 100)
            self.assertEqual(
                self.seq.ingest(180 + i * 120, 100, 105 + i * 3, 99, 104 + i * 3),
                98 - i,
            )

    def test_bad(self):
        for tup in [
            (60, 100, 102, 99, 101),
            (125, 100, 102, 99, 101),
            (120, 100, 102, 101, 101),
            (120, 100, 102, 99, np.nan),
        ]:
            with self.assertRaises(ValueError):
                self.seq.ingest(*tup)


class Guard(unittest.TestCase):
    def setUp(self):
        self.bars = [
            (101, 102, 100, 101),
            (101, 103, 100.5, 102),
            (102, 102, 99, 101),
            (101, 104, 100, 103.5),
        ]

    def run_path(self, mode, d=1, bars=None, tp=None, cut=None, skip=None):
        p = SimpleNamespace(end=900, entry=100, side=d, partial=100 + d * 5)
        guard = StepGuard(mode, p, 0.1)
        stop = 100 - 5 * d
        candles = []
        for i, (o, h, l, c) in enumerate(bars or self.bars):
            if d == -1:
                o, h, l, c = 200 - o, 200 - l, 200 - h, 200 - c
            t = 900 + 60 * i
            guard.bar(t, l if d == 1 else h, int(i != skip))
            candles.append([t, o, h, l, c, int(i != skip)])
            if i == skip:
                continue
            guard.candle(t, o, h, l, c)
            sold = tp is not None and tp <= i
            reduced = cut is not None and cut <= i
            stop = guard.close(
                t + 60,
                c,
                100,
                2.5 if sold else 0,
                100 + (p.partial / 2 if sold else 50 if reduced else 0),
                0,
                0,
                0.5 if sold or reduced else 1.0,
                sold,
                stop,
            )
        candles.append([t + 60, c, c, c, c, 1])
        e = {
            "entry_time": 900,
            "exit_end": t + 120,
            "entry": 100,
            "first": 900 + tp * 60 if tp is not None else 0,
            "trim": 900 + cut * 60 if cut is not None else 0,
        }
        record = protection(p, e, np.array(candles), np.empty((0, 2)), 0.1, mode)
        self.assertEqual(record, [tuple(x[:4]) for x in guard.steps])
        return stop, guard

    def test_pre_both_directions(self):
        for d in (1, -1):
            stop, g = self.run_path("step_pre", d)
            self.assertEqual(stop, 100 - d * 1.1)
            self.assertEqual(g.steps[0][:2], [1140, "before"])

    def test_pre_cost(self):
        for d in (1, -1):
            stop, g = self.run_path("step_cost_pre", d)
            self.assertEqual(stop, 100 + 0.5 * d)
            self.assertEqual(g.steps[-1][1], "cost")

    def test_skip_entry(self):
        self.assertEqual(self.run_path("step_pre", bars=self.bars[1:])[1].steps, [])

    def test_zero_volume(self):
        self.assertEqual(self.run_path("step_both", skip=2)[1].steps, [])

    def test_post_excludes_pre(self):
        self.assertEqual(self.run_path("step_post")[1].steps, [])

    def test_target_clearance(self):
        for d in (1, -1):
            bars = [(103, 105, 103, 105), (105, 106, 104, 105.1)]
            stop, g = self.run_path("step_post", d, bars, tp=0)
            self.assertEqual(stop, 100 + 5 * d)
            self.assertEqual(g.steps[0][:2], [1020, "target"])

    def test_follow_without_target(self):
        stop, g = self.run_path("step_follow", bars=[(100, 106, 99, 106)], tp=0)
        self.assertLess(stop, 105)
        self.assertEqual(g.steps, [])

    def test_swing_after(self):
        bars = [
            (100, 106, 99, 106),
            (106, 108, 106, 107),
            (107, 107.5, 105.8, 106),
            (106, 110, 106, 109),
        ]
        stop, g = self.run_path("step_follow", bars=bars, tp=0)
        self.assertEqual(stop, 105.7)
        self.assertEqual(g.steps[0][1], "after")

    def test_reset(self):
        bars = self.bars[:3] + [(101, 107, 100, 106)]
        self.assertEqual(self.run_path("step_follow", bars=bars, tp=3)[1].steps, [])

    def test_trim(self):
        self.assertEqual(self.run_path("step_both", cut=1)[1].steps, [])

    def test_cannot_continue_beyond_new_stop(self):
        bars = self.bars + [(103, 104, 98, 101), (101, 105, 100, 104.5)]
        with self.assertRaisesRegex(ValueError, "audit invariant failed"):
            self.run_path("step_cover", bars=bars)

    def test_not_loosening(self):
        bars = self.bars[:3] + [
            (101, 104, 100.9, 103.5),
            (103, 104, 100.6, 101),
            (101, 105, 100.7, 104.5),
        ]
        _, g = self.run_path("step_cover", bars=bars)
        self.assertEqual(len(g.steps), 4)
        self.assertTrue(all(item[5] >= item[4] for item in g.steps))

    def test_owner(self):
        for who in ("manual", "mixed", "unknown"):
            with self.assertRaises(ValueError):
                walk(
                    None,
                    105,
                    0.1,
                    [],
                    {},
                    "swing",
                    owner=who,
                    trial="step_pre",
                    take_bounce=True,
                    wait_minutes=15,
                )


class Accounts(unittest.TestCase):
    def test_protocol(self):
        frozen()

    def test_round(self):
        self.assertEqual(round_signed(D("-99.75"), D(".1"), False), D("-99.8"))
        self.assertEqual(round_signed(D("-99.75"), D(".1"), True), D("-99.7"))

    def test_funds(self):
        a = [
            {"entry": 100, "initial_stop": 99, "units": 1, "side": 1},
            {"entry": 100, "initial_stop": 103, "units": 1, "side": -1},
        ]
        self.assertEqual([collateral(a, n)["below"] for n in (10, 20, 50)], [0, 1, 2])
        with self.assertRaises(ValueError):
            collateral(a, 0)

    def test_screen(self):
        q = {
            str(i): {"stamp": 1, "rank": i, "positive": i % 2, "both": int(i >= 2)}
            for i in (1, 2, 3, 13)
        }
        for mode in ("early_both", "raw_both"):
            self.assertEqual(eligible(q, mode, "primary", 1), {"2", "3"})
        self.assertEqual(eligible(q, "both", "primary", 1), {"3"})
        self.assertEqual(eligible(q, "both", "reserve", 1), {"13"})
        self.assertEqual(eligible(q, "selected", "primary", 1), {"1", "3"})
        self.assertEqual(eligible(q, "selected", "primary", 2), set())

    def test_early(self):
        self.assertEqual(origin("early_both", "primary", [1, 2, 3])[0], [1, 2])


if __name__ == "__main__":
    unittest.main()
