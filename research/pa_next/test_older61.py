import unittest
from types import SimpleNamespace

import numpy as np

from archive import utc
from chain_study import iso
from older_archive import RIGHT, START, sessions
from older_review import pnl, prefix, stats
from older_study import limits, next_pair, resize, segments
from older_volume import SWITCH, volume
from probe_archive import previous_sessions
from recent_inputs import END, SHIFT


class Calendar(unittest.TestCase):
    def test_old_window(self):
        self.assertEqual(
            list(previous_sessions()),
            [x for x in sessions() if iso(x[0]) >= "2023-09-01"],
        )

    def test_closed(self):
        dates = {iso(t) for t, _ in sessions()}
        self.assertTrue(
            {"2022-01-17", "2022-06-20", "2023-04-07", "2024-07-04"}.isdisjoint(dates)
        )
        self.assertEqual(len(dates), 669)

    def test_short(self):
        self.assertEqual(
            [iso(a) for a, b in sessions() if b - a == 12600],
            ["2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03"],
        )

    def test_ny(self):
        clocks = {iso(a): a for a, b in sessions()}
        for date, time in [("2022-02-01", "22:30"), ("2023-07-05", "21:30")]:
            self.assertEqual(clocks[date], utc(date + "T" + time) // 1000)

    def test_boundaries(self):
        a = limits("history", "primary")
        self.assertEqual((a[0], a[-1], len(a)), (START, RIGHT, 21))
        self.assertEqual(limits("original", "recent"), [SHIFT, END])
        self.assertEqual(END - SHIFT, 91 * 86400)


class Source(unittest.TestCase):
    def setUp(self):
        self.raw = np.array(
            [
                [SWITCH - 60, 10, 12, 9, 11, 30, 1, np.nan, np.nan],
                [SWITCH, 11, 12, 9, 11, 35, 1, 3.5, 37.0],
            ]
        )

    def test_estimate(self):
        x, n, low, quote = volume(self.raw, 0.1)
        self.assertEqual([n, low, quote], [1, 31.5, 37.0])
        self.assertEqual(list(x[:, 5]), [27.0, 37.0])
        np.testing.assert_array_equal(self.raw[:, :5], x[:, :5])
        self.assertEqual(self.raw[0, 5], 30)

    def test_observed_missing(self):
        self.raw[1, 8] = np.nan
        with self.assertRaises(ValueError):
            volume(self.raw, 0.1)

    def test_inconsistent(self):
        self.raw[1, 7] = 3
        with self.assertRaises(ValueError):
            volume(self.raw, 0.1)

    def test_non_trades(self):
        self.raw[1, 8] = 0
        with self.assertRaises(ValueError):
            volume(self.raw, 0.1)

    def test_face(self):
        for x in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                volume(self.raw, x)

    def test_boundary_label(self):
        rows = [{"stamp": 1, "n": 15, "rank": 12, "key": "z"}]
        labels = {"z": {"settled": 100}}
        self.assertEqual(prefix(rows, labels, 100)[0], 0)
        self.assertEqual(prefix(rows, labels, 101)[:2], (1, 100))

    def test_secondary_and_sparse(self):
        a = {"stamp": 1, "n": 15, "rank": 12, "key": "a"}
        rows = [a, dict(a, n=14, key="b"), dict(a, rank=13, key="c")]
        labels = {k: {"settled": 8} for k in "abc"}
        self.assertEqual(prefix(rows, labels, 10), prefix([a], labels, 10))


class Budget(unittest.TestCase):
    def test_resize(self):
        self.assertEqual(resize(0.07, 10), 0.7)
        for x in (True, 0, 0.5, -1):
            with self.assertRaises(ValueError):
                resize(0.01, x)

    def test_increase(self):
        self.assertEqual(next_pair(0.68, 0.01, 1.19), (0.70, 1.225))
        self.assertGreater(next_pair(32, 1, 1.224)[1], 1.25)

    def test_odd(self):
        for qty, step, r in [
            (1, 1, 1),
            (0, 1, 1),
            (0.03, 0.01, 2),
            (0.02, 0.01, float("inf")),
        ]:
            with self.assertRaises(ValueError):
                next_pair(qty, step, r)

    def test_attribution(self):
        r = SimpleNamespace(
            t=np.array([60, 90, 120, 150, 180]),
            nav=np.array([500, 501, 500, 502, 501]),
            tx={"x": {"exit_end": 120, "net": 0, "giveback": 1}},
        )
        a, b = list(segments(r, {}, [60, 120, 180]))
        self.assertEqual((a["n"], b["n"], a["net"], b["net"], b["dd"]), (1, 0, 0, 1, 1))

    def test_marks(self):
        self.assertEqual(
            stats({0: [3], 1: [1, 2], 2: [-5], 3: [2], 4: [-10]}, 0, 3), (0.0, 5.0)
        )


class Settled(unittest.TestCase):
    def setUp(self):
        self.m = np.array(
            [[60, 10, 12, 9, 11, 2], [120, 11, 13, 10, 11, 2], [180, 11, 14, 9, 9, 3]]
        )
        f = np.array([[60, 0.1], [120, 0.01], [180, 0.01], [240, 0.01]])
        self.tape = SimpleNamespace(
            meta={"A": {"minSz": "1", "lotSz": "1", "ctVal": "1"}},
            prices=lambda _, s: (self.m, f),
        )
        self.r = {
            "symbol": "A",
            "qty": "2",
            "next_qty": "4",
            "stress": "1",
            "next_stress": "2",
            "entry_time": 60,
            "exit_end": 240,
            "side": 1,
            "entry": 10,
            "fee": 0,
            "extra": 0,
            "first": 120,
            "trim": 0,
            "first_px": 12,
            "final": 9,
            "reason": "stop",
            "stop": 9,
            "original": 9,
            "net": 0.67,
            "peak": 2.78,
            "back": 2.11,
        }

    def test_prorated(self):
        path = pnl(self.r, self.tape)
        self.assertAlmostEqual(sum(path.values()), 0.67)

    def test_short(self):
        x = dict(
            self.r,
            side=-1,
            stop=11,
            original=11,
            first=0,
            trim=120,
            trim_px=12,
            peak=0,
            back=0,
            net=-0.67,
        )
        self.assertAlmostEqual(sum(pnl(x, self.tape).values()), -0.67)

    def test_cannot_widen(self):
        with self.assertRaises(ValueError):
            pnl(dict(self.r, stop=8), self.tape)

    def test_partial(self):
        with self.assertRaises(ValueError):
            pnl(dict(self.r, trim=120), self.tape)

    def test_gap(self):
        self.m[1, 0] = 125
        with self.assertRaises(ValueError):
            pnl(self.r, self.tape)

    def test_wrong_pnl(self):
        with self.assertRaises(ValueError):
            pnl(dict(self.r, net=2), self.tape)
