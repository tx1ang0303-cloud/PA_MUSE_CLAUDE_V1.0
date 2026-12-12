import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from account import amounts, run
from minute import move, walk
from prepare import compress
from test_allocation import T, request
from waves import BEGIN, sessions, signals

SPEC = dict(ctVal="1", lotSz="0.01", minSz="0.01", listTime="1", tickSz="0.01")


def path(rows, d=1, mode="guard", rates=None, owner="system"):
    p = request(side=d).plan
    bars = [(T + i * 60, *r) for i, r in enumerate(rows)]
    return walk(p, 100 + 2 * d, 0.01, bars, rates or {}, mode, owner=owner)


class Paths(unittest.TestCase):
    def test_long_hits_stop_first(self):
        a = path([(99.9, 105, 98, 104, 1)])
        self.assertEqual((a["reason"], a["ambiguous"], a["first"]), ("stop", 1, 0))

    def test_short_partial_then_stop(self):
        a = path([(100, 100, 97, 98, 1), (98, 102, 96, 99, 1)], -1)
        self.assertEqual((a["first"], a["reason"]), (T, "stop"))
        self.assertAlmostEqual(a["gross_r"] * a["unit"], 0.5)

    def test_manual_forbidden(self):
        with self.assertRaises(ValueError):
            path([], owner="manual")

    def test_gap_and_funding(self):
        a = path(
            [(100, 100, 100, 100, 1), (98, 99, 97, 98, 1)], rates={T: 1, T + 60: 0.001}
        )
        self.assertEqual(a["reason"], "gap_stop")
        self.assertEqual(a["overrun"], 1)
        self.assertAlmostEqual(a["carry_r"] * a["unit"], 0.098)

    def test_funding_after_partial(self):
        a = path(
            [(100, 103, 100, 102, 1), (102, 104, 102, 104, 1)], rates={T + 60: 0.002}
        )
        self.assertAlmostEqual(a["carry_r"] * a["unit"], 0.102)

    def test_no_volume_no_fill(self):
        self.assertIsNone(path([(100, 200, 50, 100, 0)] * 15))

    def test_no_retroactive_stop(self):
        a = path([(100, 100.9, 99.1, 100.9, 1)] * 15 + [(99.1, 100, 99, 99.5, 1)])
        self.assertEqual(a["exit_end"], T + 960)
        self.assertEqual(a["reason"], "gap_stop")
        self.assertAlmostEqual(a["stop"], 99.5)

    def test_crossed_basis(self):
        a = path([(100, 102, 99.5, 99.6, 1)] * 15 + [(99.3, 100, 99.1, 99.8, 1)])
        self.assertEqual(a["reason"], "crossed_guard")
        self.assertAlmostEqual(a["gross_r"] * a["unit"], 0.65)

    def test_both_sides_never_widen(self):
        for d in (1, -1):
            p = request(side=d).plan
            old = p.stop
            for i in range(40):
                new = move(
                    p, old, p.entry, 100 + d * (i % 9), 0.01, 0.02, 0.5, i >= 9, "guard"
                )
                self.assertGreaterEqual(d * (new - old), 0)
                old = new

    def test_gap_pending(self):
        with self.assertRaises(ValueError):
            walk(
                request().plan,
                102,
                0.01,
                [(T + 60, 100, 105, 98, 104, 1)],
                {},
                "fixed",
                owner="system",
            )

    def test_slots_and_replacement(self):
        ps = [
            request(
                s,
                goal=101.7 if s == "AAA" else 106,
                market="stock" if s == "ZZZ" else "crypto",
            ).plan
            for s in ["AAA", "BBB", "CCC", "DDD", "EEE", "ZZZ"]
        ]
        specs = {p.symbol: SPEC for p in ps}
        seen = []
        _, orders, swaps, stats = run(
            ps, specs, lambda p: seen.append(p.symbol), "replace"
        )
        self.assertEqual(stats["peak_slots"], 5)
        self.assertEqual(len(orders), 5)
        self.assertEqual(len(swaps), 1)
        self.assertNotIn("AAA", seen)
        self.assertIn("ZZZ", seen)

    def test_cannot_split(self):
        self.assertIsNone(amounts(request().plan, dict(SPEC, minSz="1"), 500))

    def test_half_day_and_DST(self):
        def t(m, d, h, mins=0):
            return int(
                datetime(2026, m, d, h, mins, tzinfo=ZoneInfo("UTC")).timestamp()
            )

        self.assertIn(t(3, 6, 14, 30), sessions())
        self.assertIn(t(3, 9, 13, 30), sessions())
        self.assertNotIn(t(7, 3, 14), sessions())
        self.assertEqual(sessions()[t(11, 27, 15)][0], t(11, 27, 17, 45))
        self.assertNotIn(t(11, 27, 18), sessions())

    def test_missing_minute(self):
        data = np.array([[T + i * 60, 10, 11, 9, 10, 1] for i in range(30) if i != 2])
        r = compress(data)
        self.assertEqual(r.shape, (1, 6))
        self.assertEqual(r[0, -1], 15)

    def test_prefix(self):
        raw = []
        for i in range(50):
            level = 98 if i % 2 else 103
            bar = (level, level + 1, level - 1, level, 10)
            if i == 33:
                bar = (97, 98.1, 96.8, 98, 10)
            for j in range(4):
                raw.append((BEGIN + 3600 * i + j * 900, *bar))
        short = signals(np.array(raw[:136]), "AAA", "crypto", SPEC)
        full = signals(np.array(raw), "AAA", "crypto", SPEC)
        self.assertTrue(short)
        self.assertEqual(short, [r for r in full if r[0].end <= BEGIN + 34 * 3600])
