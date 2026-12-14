import unittest
from types import SimpleNamespace as NS

import numpy as np

from space103_audit import placebo, verify_price
from space103_fee import check, reserve
from space103_signal import Room, breaks, measure, proposal, score_old, select


def case():
    x = np.tile(np.array([0.0, 95.0, 100.0, 90.0, 96.0, 200.0]), (32, 1))
    x[:, 0] = np.arange(len(x)) * 3600
    x[24, 1:5] = [99, 104, 98, 103]
    x[25, 1:5] = [103, 105, 102, 104]
    x[26, 1:5] = [102, 104, 101, 103]
    return x


def events(x, d=1):
    return [e for e in breaks(x, x[:, 5] > 0, d) if e[0] == 24]


def pair(x, d=1):
    (evt,) = events(x, d)
    return proposal(
        "ABC", dict(market="crypto", tickSz=".01"), d, x, evt, (0.2 * d, 1, 1, 9)
    )


class Measuring(unittest.TestCase):
    def test_protocol(self):
        check()

    def test_positive_gap(self):
        p, z = pair(case())
        self.assertEqual(
            (p.origin, p.t, p.entry, p.stop, p.source),
            (25 * 3600, 27 * 3600, 104.01, 100.99, "gap"),
        )
        self.assertEqual(
            (z.base, z.barrier, z.test, z.objective, z.band),
            (90, 100, 101, 110, "clear"),
        )

    def test_short_gap(self):
        x = case()
        x[:, 1:5] = 200 - x[:, [1, 3, 2, 4]]
        p, z = pair(x, -1)
        self.assertEqual((p.entry, p.stop, p.source), (95.99, 99.01, "gap"))
        self.assertEqual(
            (z.base, z.barrier, z.test, z.objective, z.band),
            (110, 100, 99, 90, "clear"),
        )

    def test_negative_gap(self):
        x = case()
        x[26, 3] = 99
        p, z = pair(x)
        self.assertEqual((p.source, z.objective), ("overlap", 109))
        self.assertEqual(z.band, "thin")
        x[26, 3] = 100
        self.assertEqual(pair(x)[0].source, "overlap")

    def test_close_inside_veto(self):
        x = case()
        x[25, 3:5] = [99, 100]
        self.assertFalse(events(x))

    def test_late_probe(self):
        x = case()
        x[26:31, 1:5] = x[25, 1:5]
        x[31, 1:5] = [102, 104, 101, 103]
        self.assertFalse(events(x))
        x[30, 1:5] = x[31, 1:5]
        self.assertEqual(events(x)[0][1], 30)

    def test_nontrading(self):
        for i in (0, 24, 26):
            x = case()
            x[i, 5] = 0
            self.assertFalse(events(x))

    def test_no_lookahead(self):
        x = case()
        x[27:, 1:5] *= 10
        self.assertEqual(pair(x), pair(case()[:27]))
        self.assertFalse(events(case()[:26]))

    def test_first_trigger_too_narrow(self):
        x = case()
        x[26, 1:5] = [102, 102.4, 101.5, 102.3]
        self.assertIsNone(pair(x))

    def test_nearest_and_spent(self):
        self.assertEqual(measure(1, 104, 100, 0.01, 90, 100, 101, 110).band, "spent")
        self.assertEqual(measure(1, 110, 100, 0.01, 90, 100, 101, 109.99).band, "spent")
        self.assertEqual(measure(1, 105, 100, 0.01, 90, 100, 101, 105).band, "thin")
        self.assertEqual(measure(1, 105, 100, 0.01, 110, 100, 101, 105).band, "unknown")

    def test_old_prefix(self):
        a = np.tile(np.array([0.0, 95.0, 100.0, 90.0, 96.0, 200.0]), (115, 1))
        a[:, 0] = np.arange(len(a)) * 900
        a[112:, 2] = 110
        a[74, 3] = 60
        a[74, 5] = 0
        p = NS(
            side=1,
            entry=104.0,
            stop=100.0,
            level=100.0,
            initial=112 * 900,
            origin=112 * 900,
        )
        spec = dict(tickSz=".01")
        self.assertEqual(score_old(p, a, spec).band, "clear")
        self.assertEqual(score_old(p, a, spec).objective, 110)
        self.assertEqual(score_old(p, np.delete(a, 44, axis=0), spec).band, "unknown")

    def test_signed_price_audit(self):
        z = measure(-1, 99.0, 103.0, 0.01, -110, -100, -99.0, -95)
        row = vars(z) | dict(side=-1, entry=99, stop=103)
        verify_price(row, 0.01, (-110, -100, -99, -95))
        with self.assertRaises(ValueError):
            verify_price(row | dict(objective=91), 0.01, (-110, -100, -99, -95))

    def test_same_time_priority(self):
        p, r = pair(case())
        z = NS(source="parent", t=p.t, s=p.s, score=0.1)
        self.assertEqual(select("plus", [(z, Room("spent"))], [(p, r)]), [z])
        self.assertEqual(select("swap", [(z, Room("spent"))], [(p, r)]), [p])
        self.assertEqual(select("spare", [(z, Room("spent"))], [(p, r)]), [])

    def test_published_only(self):
        x = np.array(
            [[10.0, 0.02], [604800.0, 0.01], [604801.0, -0.02], [604810.0, 0.5]]
        )
        self.assertEqual(reserve(x, 604810, 1, "week"), 0.02)
        self.assertEqual(reserve(x, 604811, -1, "week"), 0.02)
        self.assertEqual(reserve(x, 604810, 1, "last"), 0.0)
        self.assertEqual(reserve(x, 604810, -1, "last"), 0.02)

    def test_stale_or_empty(self):
        x = np.array([[1.0, 0.2]])
        self.assertEqual(reserve(x, 604802, 1, "week"), 0)
        self.assertEqual(reserve(x, 1, 1, "last"), 0)
        self.assertEqual(reserve(x, 1, 1, "fixed"), 0.0025)

    def test_placebo_identity(self):
        r = placebo([dict(market="stock", side="-1", band="clear", net=1)], {})
        self.assertEqual(
            (r["removed"], r["fixed"], r["median"], r["tail"]), (0, 0, 0, 1)
        )
