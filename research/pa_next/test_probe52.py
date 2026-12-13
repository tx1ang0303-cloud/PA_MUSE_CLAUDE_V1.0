"""PA52 offline formation and ledger regression cases."""

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from probe_archive import previous_sessions
from probe_check import audit_signal, benchmark
from probe_funding import on_minute
from probe_origins import gross
from probe_review import displacement
from probe_signal import flag, protocol


class Formation(unittest.TestCase):
    def setUp(self):
        self.a = np.array(
            [[900 + 60 * i, 102, 103, 101, 102, 8] for i in range(15)], float
        )
        self.a[:4, 1:5] = [
            [100, 101, 99, 100],
            [100, 102, 99.5, 101.5],
            [101, 101.5, 99.3, 100],
            [100, 103, 99.6, 102.5],
        ]

    def run_case(self, d=1, edge=99):
        a = self.a.copy()
        if d == -1:
            a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
            edge = 200 - edge
        r = flag(a, edge, d, 1800, owner="system")
        audit_signal(a, SimpleNamespace(end=1800, side=d), r, edge)
        return r

    def test_protocol(self):
        protocol()

    def test_both_directions(self):
        for d in (1, -1):
            r = self.run_case(d)
            self.assertEqual(
                [r[k] for k in ("touch", "low", "one", "dip", "two", "both")],
                [0, 0, 1, 2, 3, 1],
            )
            self.assertEqual(r["prior"], 100 + d)

    def test_missing_touch(self):
        self.assertEqual(self.run_case(edge=97)["touch"], -1)

    def test_break_does_not_imply_second(self):
        self.a[2, 3] = 98
        for d in (1, -1):
            r = self.run_case(d)
            self.assertEqual((r["breakout"], r["higher"], r["both"]), (1, 0, 0))

    def test_second_does_not_imply_break(self):
        self.a[0, 2] = 103
        self.a[1, 2] = 104
        for d in (1, -1):
            r = self.run_case(d)
            self.assertEqual((r["breakout"], r["second"], r["both"]), (0, 1, 0))

    def test_rejection_after_cross(self):
        self.a[-1, 4] = 101
        r = self.run_case()
        self.assertEqual((r["break_at"], r["breakout"], r["both"]), (1, 0, 0))

    def test_dip_high_equality(self):
        self.a[-1, 4] = 101.5
        self.assertEqual(self.run_case()["held"], 0)

    def test_equal_low(self):
        self.a[2, 3] = 99
        self.assertEqual(self.run_case()["both"], 1)

    def test_touch_and_recovery_not_same_bar(self):
        self.a[0, 4] = 100.75
        self.a[1, 4] = 100
        self.assertEqual(self.run_case()["one"], 3)
        self.assertEqual(self.run_case()["both"], 0)

    def test_no_down_close(self):
        self.a[2, 4] = 101.5
        self.assertEqual(self.run_case()["dip"], -1)

    def test_weak_second_close(self):
        self.a[3, 4] = 100.2
        self.assertEqual(self.run_case()["two"], -1)

    def test_half_range(self):
        self.a[3, 4] = 101.3
        for d in (1, -1):
            self.assertEqual(self.run_case(d)["both"], 1)

    def test_zero_volume(self):
        self.a[-1, -1] = 0
        self.assertEqual(self.run_case()["valid"], 0)

    def test_bad_data(self):
        for i, j, x in [
            (0, 4, np.nan),
            (2, 0, 960),
            (4, 5, -1),
            (0, 1, 98),
            (14, 0, 1800),
        ]:
            z = self.a.copy()
            z[i, j] = x
            with self.assertRaises(ValueError):
                flag(z, 99, 1, 1800, owner="system")

    def test_invalid_clock(self):
        for a in (self.a[1:], np.vstack((self.a, self.a[-1]))):
            with self.assertRaises(ValueError):
                flag(a, 99, 1, 1800, owner="system")
        with self.assertRaises(ValueError):
            flag(self.a, 99, 1, 1860, owner="system")

    def test_owner(self):
        for who in ("manual", "mixed", "unknown"):
            with self.assertRaises(ValueError):
                flag(self.a, 99, 1, 1800, owner=who)

    def test_check_corruption(self):
        r = self.run_case()
        r["one"] = 3
        with self.assertRaises(ValueError):
            audit_signal(self.a, SimpleNamespace(side=1, end=1800), r, 99)


class Archive(unittest.TestCase):
    def feed(self, x=3603, y=7208):
        return pd.DataFrame(
            {
                "instrument_name": ["X-USDT-SWAP"] * 2,
                "funding_time": [1000 * x, 1000 * y],
                "funding_rate": [-0.01, 0.01],
            }
        )

    def test_ny_clock(self):
        dates = {
            datetime.fromtimestamp(t, UTC).strftime("%Y%m%d"): (
                (t % 86400) // 60,
                (b - t) // 60,
            )
            for t, b in previous_sessions()
        }
        self.assertNotIn("20240704", dates)
        self.assertNotIn("20231123", dates)
        self.assertEqual(dates["20240703"], (810, 210))
        self.assertEqual(dates["20231124"], (870, 210))
        self.assertEqual(dates["20231127"], (870, 390))

    def test_offsets(self):
        rows, delay = on_minute(self.feed(), "X", 3600, 10800)
        np.testing.assert_equal(rows, [[3600, -0.01], [7200, 0.01]])
        np.testing.assert_equal(delay, [3, 8])

    def test_bad_offsets(self):
        for x, y in [
            (3660, 7200),
            (3601, 3659),
            (3500, 7200),
            (3600, 10800),
            (3600.2, 7200),
        ]:
            with self.assertRaises(ValueError):
                on_minute(self.feed(x, y), "X", 3600, 10800)
        with self.assertRaises(ValueError):
            on_minute(self.feed(), "Y", 3600, 10800)
        with self.assertRaises(ValueError):
            on_minute(self.feed(), "X", 3600, 40000)


class Books(unittest.TestCase):
    def setUp(self):
        self.f = {
            k: {
                "market": "stock" if k == "c" else "crypto",
                "family": "F",
                "side": 1,
                "both": int(k != "b"),
            }
            for k in "abc"
        }

    def test_matched(self):
        items = [("a", 1), ("b", -1), ("c", 3)]
        r = benchmark(items, "both", self.f)
        self.assertEqual(r, benchmark(items[::-1], "both", self.f))
        self.assertEqual((r["net"], r["movable"], r["lower"], r["upper"]), (4, 1, 2, 4))
        self.assertTrue(0.47 < r["at_least"] < 0.53)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            benchmark([("a", 1), ("a", 2)], "both", self.f)

    def test_reallocation(self):
        old = {
            "a": {"qty": 1, "net": 1, "peak": 2},
            "b": {"qty": 1, "net": -2, "peak": 0},
        }
        new = {
            "a": {"qty": 2, "net": 2, "peak": 4},
            "c": {"qty": 1, "net": -3, "peak": 0},
        }
        r = displacement(old, new, "both", self.f)
        self.assertEqual(
            [
                r[k]
                for k in (
                    "fixed",
                    "resized",
                    "fresh",
                    "avoided_never",
                    "new_never",
                    "raised",
                    "worse",
                )
            ],
            [1, 1, -3, 1, 1, 1, 1],
        )
        new["a"]["net"] = 10
        with self.assertRaises(ValueError):
            displacement(old, new, "both", self.f)

    def test_concurrent(self):
        a = {
            "symbol": "X",
            "entry": 10,
            "qty": 10,
            "entry_time": 60,
            "exit_end": 300,
            "first": 120,
            "trim": 0,
        }
        b = dict(a, entry_time=180, first=0, qty=8)
        meta = {"X": {"ctVal": "0.5"}}
        r = gross([a, b], meta)
        self.assertEqual(
            (r["single"], r["concurrent"], r["vs_initial"]), (50, 65, 0.13)
        )
        self.assertEqual(gross([dict(a, first=0, trim=120), b], meta), r)
        self.assertEqual(gross([dict(a, exit_end=180), b], meta)["concurrent"], 50)
        self.assertEqual(gross([], meta)["concurrent"], 0)


if __name__ == "__main__":
    unittest.main()
