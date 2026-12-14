import unittest
from dataclasses import replace

import numpy as np

from edge93_signal import Trade, check, choose, delayed, draft, propose
from swing87_engine import policy
from triangle88_signal import Idea


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.t = 28800
        self.hi = 86400
        self.a = np.tile(np.array([0.0, 101, 103, 99, 102, 1]), (66, 1))
        self.a[:, 0] = np.arange(66) * 900
        self.a[:16, 2] = 101.5
        self.a[31, 4] = 102.0
        self.p = draft(
            Idea(
                "ETH",
                "crypto",
                1,
                "B",
                1,
                0,
                28800,
                104.0,
                95.0,
                2.0,
                0.2,
                1,
                12,
                100.0,
                2,
                4,
                95.0,
                95.0,
                False,
                False,
                False,
                28800,
                "parent",
            ),
            self.a,
        )
        self.specs = {
            "ETH": {"tickSz": "0.1", "minSz": "0.1", "lotSz": "0.1", "ctVal": "1"}
        }

    def proposal(self, arm="level", p=None):
        return propose(p or self.p, self.a, 0.1, self.hi, arm)

    def trade(self, p):
        return Trade(p, policy("clock", [p], {}), 0.1, (2, 2, 1, 200), specs=self.specs)

    def test_check(self):
        check()

    def test_prices(self):
        for name, price in [
            ("level", 100),
            ("halfway", 101),
            ("prior", 101.5),
            ("bank", 104),
            ("subset", 104),
        ]:
            z = self.proposal(name)
            self.assertEqual(price, z.entry)
            self.assertEqual(z.stop, 95)
            self.assertEqual(z.t, 28800)

    def test_close(self):
        self.assertIsNone(self.proposal(p=replace(self.p, level=102)))
        self.assertIsNone(self.proposal(p=replace(self.p, stop=99.1)))
        self.assertEqual(self.proposal(p=replace(self.p, level=100.08)).entry, 100.0)

    def test_no_fill_on_touch(self):
        h = self.trade(self.proposal())
        h.step(self.t, np.array([self.t, 101.0, 130.0, 100.0, 102.0, 1]), 0.0)
        self.assertFalse(h.start)
        h.step(
            self.t + 900, np.array([self.t + 900, 101.0, 130.0, 99.9, 101.0, 1]), 0.0
        )
        self.assertEqual(h.start, self.t + 900)
        self.assertFalse(h.h.be or h.h.tp or h.tag)
        self.assertLess(h.peak, 2.0)

    def test_gap_through_stop(self):
        h = self.trade(self.proposal())
        h.step(self.t, np.array([self.t, 91.0, 104.0, 90.0, 93.0, 1]), 0.0)
        self.assertEqual(h.start, self.t)
        self.assertEqual(h.h.e, 100)
        self.assertEqual(h.h.x, 91.0)
        self.assertEqual(h.tag, "gap_stop")
        self.assertLess(h.cash, -18)

    def test_mirror(self):
        p = replace(self.p, side=-1, stop=105.0, entry=96.0, level=99.94, settle=98.0)
        h = self.trade(self.proposal(p=p))
        self.assertEqual(h.p.entry, 100)
        h.step(self.t, np.array([self.t, 99.0, 100.1, 84.0, 99.0, 1]), 0.0)
        self.assertEqual(h.start, self.t)
        self.assertFalse(h.h.be or h.h.tp)

    def test_reclaim_prefix(self):
        z = self.proposal("reclaim")
        self.assertEqual(z.t, self.t + 900)
        self.assertEqual(z.entry, 103.1)
        self.assertEqual(z.ttl, 27900)
        self.a[33:, 1:5] = 1.0
        self.assertEqual(z, self.proposal("reclaim"))
        self.a[32, 3] = 95.0
        self.assertIsNone(self.proposal("reclaim"))

    def test_confirmed(self):
        self.assertIsNone(self.proposal("after"))
        self.a[33, 2] = 104.0
        late = self.proposal("after")
        self.assertEqual(late.t, self.t + 1800)
        self.assertIsNone(self.proposal("firm"))
        self.a[33, 2] = 106.0
        self.a[33, 4] = 105.0
        z = self.proposal("firm")
        self.assertEqual(z.t, late.t)
        self.a[34:, 2] = 120.0
        self.assertEqual(z, self.proposal("firm"))

    def test_stale(self):
        self.a[63, 2:5] = [106.0, 99.0, 105.0]
        self.assertIsNone(self.proposal("after"))
        self.a[62, 2:5] = [106.0, 99.0, 105.0]
        self.assertIsNone(delayed(self.proposal("after"), self.a, self.hi))
        self.a[32, 5] = 0
        self.assertIsNone(self.proposal("after"))

    def test_delay(self):
        self.assertIsNone(delayed(self.proposal(), self.a, self.hi))
        self.assertEqual(
            delayed(self.proposal("bank"), self.a, self.hi).t, self.t + 900
        )
        self.a[32, 3] = 100.5
        self.assertEqual(delayed(self.proposal(), self.a, self.hi).ttl, 27900)

    def test_same_slot(self):
        x = choose(
            [self.p, replace(self.p, score=5.0)],
            {"ETH": (self.a, None)},
            self.specs,
            self.hi,
            "level",
        )
        self.assertEqual(len(x), 1)
        self.assertEqual(x[0].score, 5.0)
