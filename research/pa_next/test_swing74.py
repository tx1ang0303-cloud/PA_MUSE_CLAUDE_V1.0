import unittest

import numpy as np

from follow73_data import Breakout
from follow73_trade import Timer
from swing74_entry import BAR, FOUR, Position, check, protect, variants
from swing74_run import attribution, delta
from trend70_data import START
from wave71_audit import orders
from wave71_book import run


def fixture(side=1):
    q = Breakout(
        "X",
        "crypto",
        side,
        "B",
        1,
        START,
        START,
        100.0,
        100 - side * 10,
        2.0,
        side * 0.25,
        2,
        20,
        100 - side * 3,
    )
    bars = [[96.0, 97.0, 95.0, 96.0] for _ in range(16)]
    bars[0] = [94.0, 96.0, 93.0, 95.0]
    bars[10] = [96.0, 96.2, 94.0, 95.0]
    bars[11] = [95.0, 98.0, 94.2, 97.5]
    bars[15] = [97.0, 99.99, 96.0, 99.0]
    bars += [[98.0, 98.2, 95.5, 96.0], [96.0, 99.0, 95.7, 98.9]]
    bars += [[98.0, 98.5, 97.0, 98.1] for _ in range(46)]
    if side < 0:
        bars = [[200 - o, 200 - l, 200 - h, 200 - c] for o, h, l, c in bars]
    return q, np.array([[START + (j - 16) * BAR, *b, 1] for j, b in enumerate(bars)])


def book(plan, arr, delay=0):
    specs = {"X": {"ctVal": "0.01", "tickSz": "0.01", "minSz": "1", "lotSz": "1"}}
    result = run(
        [plan],
        {"X": (arr, [])},
        specs,
        {"X": {}},
        Timer(arm="extend", delay=delay),
        START,
        START + 12 * 3600,
        trade_type=Position,
    )
    orders(result.log, len(result.trades))
    return result


class TestSmall(unittest.TestCase):
    def setUp(self):
        self.q, self.a = fixture()

    def plans(self):
        return variants(self.q, self.a, 0.01)

    def test_locked(self):
        check()

    def test_price_gate(self):
        for d in (-1, 1):
            q, a = fixture(d)
            z = variants(q, a, 0.01)
            self.assertEqual(z["gate_wide"].t, z["wait"].t)
            self.assertEqual(z["gate"].entry, q.entry)
            self.assertEqual(z["gate_wide"].stop, q.stop)
            self.assertAlmostEqual(d * (100 - z["gate"].stop), 4.51)

    def test_fresh_touch(self):
        self.a[16, 2] = 101
        self.a[17, 1:5] = [96, 97, 95.1, 96.5]
        self.a[18, 1:5] = [96, 98.8, 95.6, 98.5]
        z = self.plans()["gate"]
        self.assertEqual(z.t, START + 3 * BAR)
        self.assertFalse(book(z, self.a).trades)
        self.a[16 + 21, 2] = 100.5
        self.assertEqual(book(z, self.a).trades[0]["start"], START + 21 * BAR)

    def test_mirror(self):
        for d in (1, -1):
            q, a = fixture(d)
            z = variants(q, a, 0.01)
            for label, distance in [
                ("ref", 10),
                ("signal", 7.01),
                ("pivot", 6.01),
                ("wait", 4.51),
                ("wait_wide", 10),
            ]:
                self.assertAlmostEqual(d * (100 - z[label].stop), distance)
            self.assertAlmostEqual(d * (100 - z["wait"].entry), 0.99)
            self.assertEqual(z["wait"].t, START + 1800)
            self.assertEqual(z["wait"].entry, z["wait_wide"].entry)

    def test_truncate(self):
        self.assertEqual(self.plans(), variants(self.q, self.a[:18], 0.01))
        for n in (16, 17):
            short = variants(self.q, self.a[:n], 0.01)
            self.assertNotIn("wait", short)
            for k, v in short.items():
                self.assertEqual(self.plans()[k], v)

    def test_no_emerging_pivot(self):
        self.a[14, 3] = 93.5
        z = self.plans()
        self.assertEqual(z["ref"], z["pivot"])

    def test_body(self):
        self.a[11, 1] = 97.6
        self.a[12:16, 1] = self.a[12:16, 4]
        self.assertEqual(self.plans()["pivot"].anchor, 0)

    def test_zero(self):
        self.a[10, 5] = 0
        self.assertEqual(self.plans()["pivot"].anchor, 0)
        self.a[16, 5] = 0
        self.assertNotIn("wait", self.plans())

    def test_gap(self):
        self.a = np.delete(self.a, 16, axis=0)
        self.assertNotIn("wait", self.plans())

    def test_low(self):
        self.a[16, 3] = 90
        self.assertNotIn("wait", self.plans())

    def test_no_chase(self):
        self.a[17, 2:3] = 101
        self.a[17, 4] = 100.9
        self.assertNotIn("wait", self.plans())

    def test_minimum(self):
        for d in (-1, 1):
            q, a = fixture(d)
            p = variants(q, a, 0.01)["ref"]
            self.assertAlmostEqual(protect(p, 100 - d * 0.02, 0.01).R, 1.2)
            self.assertIsNone(protect(p, 100 - d * 10, 0.01))

    def test_expiry(self):
        self.a[16 + 32, 2] = 99.9
        for delay in (0, BAR):
            b = book(self.plans()["wait"], self.a, delay)
            self.assertEqual(b.log[-1]["action"], "expiry")
            self.assertEqual(b.log[-1]["t"], START + 2 * FOUR)
            self.assertEqual(len(b.trades), 0)

    def test_before_expiry(self):
        self.a[16 + 31, 2] = 99.9
        z = book(self.plans()["wait"], self.a).trades[0]
        self.assertEqual(z["start"], START + 31 * BAR)

    def test_admission_delay(self):
        self.a[18, 2] = 99.1
        self.assertEqual(len(book(self.plans()["wait"], self.a).trades), 1)
        self.assertEqual(book(self.plans()["wait"], self.a, BAR).reasons["missed"], 1)

    def test_change_attribution(self):
        def r(name, n):
            return {
                "s": name,
                "side": 1,
                "origin": 10,
                "start": 20,
                "fill": 98,
                "tag": "stop",
                "net": n,
            }

        x = attribution(list(delta([r("A", 1), r("B", -3)], [r("A", -2), r("C", 4)])))
        self.assertEqual(
            [
                x[k]
                for k in (
                    "lost",
                    "worse",
                    "stopped",
                    "omitted_net",
                    "added_net",
                    "gain",
                )
            ],
            [1, 1, 1, 3, 4, 4],
        )
        with self.assertRaises(ValueError):
            list(delta([r("A", 1), r("A", 3)], []))
