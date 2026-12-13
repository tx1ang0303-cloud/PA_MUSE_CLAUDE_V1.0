import unittest
from dataclasses import replace

import numpy as np

from scale81_ceiling import NAMES, PANEL, summarize
from scale81_shared import Shared, check_addendum
from scale81_size import Plan, check
from scale81_trade import Position
from test_follow73 import P
from trend70_data import START


def make(arm="one_resume", d=1, bar=900, fee=14, slip=0, cls=Position):
    p = replace(P, side=d, stop=100 - 10 * d, level=100 - 0.2 * d)
    h = cls(
        p, Plan(choice=arm, bar=bar, fee=fee, slip=slip), 0.01, (100, 0.1, 1.24, 10.005)
    )
    h.info = {"lotSz": "1", "minSz": "1", "ctVal": "0.001"}
    h.snapshot = (500, 10.005, 1.24, False)
    return h


def step(h, i, prices, rate=0, vol=1, last=False):
    o, hi, lo, c = prices
    if h.core.d < 0:
        o, hi, lo, c = 200 - o, 200 - lo, 200 - hi, 200 - c
    t = START + i * h.core.rule.bar
    h.step(t, np.array([t, o, hi, lo, c, vol], dtype=float), rate, last)


path = [
    (100, 111, 99.8, 110.5),
    (110.5, 112, 110, 111.5),
    (111.5, 111.6, 110.2, 110.4),
    (110.4, 112.5, 110.3, 112),
]


def prime(h):
    for i, r in enumerate(path):
        step(h, i, r)


class ScaleTest(unittest.TestCase):
    def test_protect_original(self):
        check_addendum()
        for d in (1, -1):
            a, b = make(d=d), make(d=d, cls=Shared)
            prime(a)
            prime(b)
            self.assertGreater(b.ticket.units, 0)
            self.assertLess(b.ticket.units, a.ticket.units)
            self.assertEqual(b.ticket.line, b.core.stop)
            for h in (a, b):
                step(h, 4, (112, 114, 109, 111))
                self.assertGreater(h.ticket.opened, 0)
            self.assertEqual(a.ticket.why, "line")
            self.assertFalse(b.ticket.exited)
            self.assertEqual(a.core.stop, b.core.stop)
            step(b, 5, (111, 112, 98, 99))
            self.assertTrue(b.ticket.exited)

    def test_hindsight_bound(self):
        g = dict(dict.fromkeys(PANEL, "panel"), fills="2", net="1")
        x, y = dict.fromkeys(NAMES, -1), dict.fromkeys(NAMES, 2)
        x["one"] = 0.5
        y["two_fast"] = 3
        z = summarize(g, {"x": x, "y": y})
        self.assertEqual(z["ceiling"], 3.5)
        self.assertEqual(z["partial"], 2.5)
        self.assertEqual(z["improved"], 2)

    def test_anchors(self):
        check()
        for d in (1, -1):
            h = make(d=d)
            prime(h)
            self.assertEqual(h.partial, 100 + 10 * d)
            self.assertEqual(h.ticket.status, "proposed")
            self.assertEqual(h.ticket.signal, START + 3600)
            self.assertEqual(h.ticket.opened, 0)
            step(h, 4, (112, 114, 111, 113), 0.0001)
            x = h.ticket
            self.assertEqual(x.opened, START + 3600)
            self.assertLessEqual(x.units, h.u / 2)
            self.assertGreaterEqual(x.adverse, x.actual_bank * 0.5 - 1e-9)
            self.assertLessEqual(x.exposure_used, h.nominal + 1e-9)
            self.assertEqual(x.carry, 0)
            step(h, 5, (113, 114, 109, 109.7), 0.0001)
            self.assertAlmostEqual(x.carry, d * 0.0001 * x.units * (100 + 13 * d))
            self.assertEqual(x.why, "line")
            self.assertFalse(h.tag)
            step(h, 6, (110, 112, 108, 111), last=True)
            z = h.ledger()
            self.assertEqual(z["end"], START + 6300)
            self.assertAlmostEqual(z["net"], z["gross"] - z["fees"] - z["funding"])
            self.assertAlmostEqual(
                z["add_net"] + z["early_net"], z["net"] - z["core_net"]
            )

    def test_through_stop_no_add(self):
        h = make()
        prime(h)
        step(h, 4, (108, 112, 107, 110))
        self.assertEqual(h.ticket.status, "through")

    def test_execution_recheck(self):
        for key in ("paused", "chase", "missing", "budget", "shock"):
            h = make()
            prime(h)
            if key == "budget":
                h.snapshot = (500.0, 451.0, 1.24, False)
            if key == "paused":
                h.snapshot = (500.0, 10.0, 1.24, True)
            step(
                h,
                4,
                (113 if key == "chase" else 112, 114, 111, 113),
                rate=0.05 if key == "shock" else 0,
                vol=int(key != "missing"),
            )
            self.assertEqual(h.ticket.status, key)
            self.assertEqual(h.ticket.opened, 0)
            step(h, 5, (112, 117, 111, 116), last=True)
            self.assertEqual(h.ledger()["add_net"], 0)

    def test_same_bar_underwater(self):
        h = make()
        step(h, 0, (100, 113, 89, 110))
        z = h.ledger()
        self.assertFalse(z["part"])
        self.assertFalse(z["add_opened"])
        self.assertLess(z["net"], 0)

    def test_no_second_trim(self):
        for arm in ("one", "guard"):
            h = make(arm)
            step(h, 0, (100, 125, 98, 121))
            step(h, 1, (121, 143, 118, 141))
            z = h.ledger()
            self.assertEqual(z["partial"], 110 if arm == "one" else 120)
            self.assertEqual(z["exit"], 140)
            self.assertAlmostEqual(z["gross"], 2.5 if arm == "one" else 3.0)

    def test_no_add_on_defense(self):
        h = make()
        for i in range(16):
            step(h, i, (100, 102, 93, 94))
        self.assertTrue(h.core.cut)
        step(h, 16, (94, 112, 93, 110))
        self.assertEqual(h.trim, "defense")
        step(h, 17, (110, 122, 110, 121))
        self.assertEqual(h.ledger()["add_signal"], 0)

    def test_minimum(self):
        h = make()
        h.info.update(minSz="50")
        prime(h)
        self.assertEqual(h.ticket.status, "minimum")
        self.assertFalse(h.ticket.units)

    def test_no_lookahead_on_fill(self):
        h = make()
        prime(h)
        step(h, 4, (112, 145, 109, 144))
        z = h.ledger()
        self.assertEqual(z["add_why"], "line")
        self.assertEqual(z["tag"], "target")
        self.assertLess(z["add_net"], 0)
        self.assertGreater(z["net"], 0)

    def test_minute_reset(self):
        for gap in (0, 31):
            h = make(bar=60)
            for i, row in enumerate(path):
                for j in range(15):
                    step(
                        h,
                        15 * i + j,
                        row if i or not j else (110, 111, 109.8, 110.5),
                        vol=int(not gap or gap != 15 * i + j),
                    )
            self.assertEqual(bool(h.ticket.signal), not gap)
