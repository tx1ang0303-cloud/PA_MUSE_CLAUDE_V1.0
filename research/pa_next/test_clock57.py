"""Boundary, causality and booking checks for the PA57 experiments."""

import unittest
from types import SimpleNamespace

import numpy as np

from clock_agree import minimum
from clock_panel import manifest, windows
from clock_profit import POLICIES, floor_at, independent, verify_plan
from clock_stress import Paid, charge
from clock_study import choose
from recent_inputs import SHIFT


def signal(key="a", clock="ny", fixed=1, local=1, rank=1, end=SHIFT):
    return {
        "key": key,
        "window": clock,
        "positive": fixed,
        "adapt": local,
        "rank": rank,
        "stamp": end,
        "second": 1,
        "breakout": 1,
        "both": 1,
        "family": "rejection",
        "pressure": 0,
        "structure": 0,
        "impulse": 0,
    }


class Hours(unittest.TestCase):
    def test_protocol(self):
        manifest()
        verify_plan()

    def test_bad_hour(self):
        for h in (True, 0.0, 8, 15, -1):
            with self.assertRaises(ValueError):
                next(windows(h))

    def test_every_day(self):
        for early, late in zip(windows(0), windows(7), strict=True):
            self.assertEqual(early[0] % 86400, 0)
            self.assertEqual(late[0] - early[1], 1800)
            self.assertEqual(late[1] - early[0], 48600)

    def test_order_sets(self):
        rows = [
            signal(),
            signal("b", "zero", 1, 0),
            signal("c", "seven", 0, 1),
            signal("d", "seven"),
        ]
        choices = choose(rows, "primary")
        self.assertEqual(choices["ny"], {"a"})
        self.assertEqual(choices["adapted"], set("acd"))
        self.assertEqual(choices["shared"], set("abd"))
        self.assertEqual(choices["extra"], set("bd"))
        self.assertEqual(choices["local"], set("cd"))
        self.assertEqual(choices["seven"], set("ad"))

    def test_start(self):
        rows = [
            signal(rank=12, end=SHIFT - 900),
            signal("b", rank=13),
            signal("c", end=SHIFT),
        ]
        self.assertEqual(choose(rows, "primary")["ny"], set("ac"))
        self.assertEqual(choose(rows, "recent")["ny"], {"c"})
        self.assertEqual(choose(rows, "reserve")["ny"], {"b"})
        with self.assertRaises(ValueError):
            choose(rows, "bad")

    def test_cannot_change_ny(self):
        with self.assertRaises(ValueError):
            choose([signal(local=0)], "primary")

    def test_pressure(self):
        rows = [dict(signal(), breakout=0, both=0, pressure=1)]
        self.assertFalse(choose(rows, "primary")["ny"])


class Protection(unittest.TestCase):
    def test_ramp(self):
        self.assertEqual(floor_at(500, "ramp"), 493.75)
        self.assertEqual(floor_at(501.25, "ramp"), 497.50)
        self.assertAlmostEqual(floor_at(502.49, "ramp"), 501.22)

    def test_above(self):
        for m in POLICIES:
            self.assertEqual(floor_at(502.50, m), 501.25)
            self.assertEqual(floor_at(506, m), 503.0)

    def test_jump(self):
        self.assertEqual(floor_at(502.49, "original"), 493.75)
        self.assertEqual(floor_at(501.25, "one_r"), 500.625)
        self.assertEqual(floor_at(501.24, "one_r"), 493.75)
        self.assertEqual(floor_at(500, "first_gain"), 493.75)
        self.assertEqual(floor_at(500.25, "first_gain"), 500.125)

    def test_monotone(self):
        for mode in POLICIES:
            prev = 0
            for j in range(401):
                h = 500 + j / 100
                v = floor_at(h, mode)
                self.assertGreaterEqual(v, max(prev, floor_at(h, "original")))
                self.assertAlmostEqual(v, independent(h, mode))
                self.assertLess(v, h)
                prev = v

    def test_bad_balance(self):
        for n in (float("inf"), float("nan"), 499):
            with self.assertRaises(ValueError):
                floor_at(n, "original")

    def test_units(self):
        x = {"reason": "stop", "first": 0, "trim": 0, "final_px": 100.0}
        self.assertAlmostEqual(charge(x, 2), 0.10)
        self.assertAlmostEqual(charge(dict(x, first=60), 2), 0.05)
        self.assertAlmostEqual(charge(dict(x, trim=60, reason="gap_stop"), 2), 0.05)
        self.assertEqual(charge(dict(x, reason="time"), 2), 0)
        self.assertEqual(charge(dict(x, reason="target"), 2), 0)
        with self.assertRaises(ValueError):
            charge(dict(x, reason="oops"), 2)

    def test_debit_only_on_close(self):
        tape = SimpleNamespace(
            prices=lambda p, s: (np.empty((0, 6)), np.empty((0, 2))),
            meta={"SOL": {"ctVal": 1}},
        )
        journal = Paid(tape, {"a": "range"}, 14)
        journal.register(
            {
                "key": "a",
                "symbol": "SOL",
                "entry_time": 60,
                "exit_end": 240,
                "qty": 2,
                "entry": 100.0,
                "side": 1,
                "final_px": 99.0,
                "reason": "gap_stop",
                "trim": 0,
                "first": 0,
                "net": -2 - 398 * 0.0014 - 198 * 0.0005,
            }
        )
        self.assertEqual(list(journal.drain(60)), [])
        ((_, entry),) = journal.drain(180)
        self.assertAlmostEqual(entry, -0.28)
        self.assertFalse(any(r["kind"] == "stop_debit" for r in journal.entries))
        ((_, final),) = journal.drain(240)
        self.assertAlmostEqual(final, -2 - 198 * 0.0019)
        self.assertEqual(journal.entries[-1]["time"], 240)


class Caps(unittest.TestCase):
    def test_skip(self):
        self.assertEqual(minimum([{"a": (90, 2.0, 1.0)}, {}]), {})
        with self.assertRaises(ValueError):
            minimum([])

    def test_intersection(self):
        x = {"a": (60, 20.0, 4.0), "b": (60, 10.0, 2.0)}
        y = {"b": (60, 5.0, 1.0), "a": (60, 40.0, 8.0)}
        self.assertEqual(minimum([x, y]), {"a": x["a"], "b": y["b"]})
        self.assertEqual(minimum([x, y]), minimum([y, x]))

    def test_incompatible(self):
        for b in [
            (61, 10.0, 1.0),
            (60, 5.0, 1.0),
            (60, 0.0, 0.0),
            (60, float("nan"), 1.0),
        ]:
            with self.assertRaises(ValueError):
                minimum([{"a": (60, 10.0, 1.0)}, {"a": b}])


if __name__ == "__main__":
    unittest.main()
