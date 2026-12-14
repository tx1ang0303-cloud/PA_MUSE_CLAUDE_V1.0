import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from sync102_audit import batches, strict
from sync102_limit import Limited, Quote, authorize, capped, confirm
from sync102_signal import SyncBook, check, partners, protect, quarter
from trend70_account import size


def plan(s, t, m="crypto"):
    return NS(s=s, t=t, m=m, entry=100.0, stop=94.0, side=1)


def holding(d=1, market="crypto", e=100.0):
    h = NS(
        stop=e - 10 * d,
        e=e,
        be=0,
        cut=False,
        due=0,
        trail=0,
        R=10.0,
        last=e + 6 * d,
        room=lambda x: d * (h.last - x) >= 0.009999,
    )
    tr = NS(
        d=d,
        slip=1 - d * 0.0005,
        cash=-0.19,
        fee=0.0019,
        h=h,
        u=1.0,
        fraction=1.0,
        tag="",
        mark=6.0,
        tick=0.01,
        part=0,
        half_net=0.0,
        start=900,
        p=NS(m=market),
    )
    tr.net = lambda x: tr.cash + tr.fraction * (d * (x - e) - tr.fee * x)
    return tr


def bars():
    return np.array(
        [
            [1800, 106, 107, 105, 106, 1],
            [2700, 106, 106, 101, 102, 1],
            [3600, 102, 102, 98, 99, 1],
        ],
        dtype=float,
    )


def scenario(positions, arm="turn", skip=False):
    b = SyncBook({}, NS(bar=900), study=arm)
    b.live = positions
    data = {k: (bars(), None) for k in positions}
    with patch("wave71_book.Book.step"):
        b.step(1800, data, {}, {}, False)
        for tr in positions.values():
            tr.mark = 1.6
            tr.h.last = 102.0
        b.step(18000 if skip else 2700, data, {}, {}, False)
    return b


class Synchronized(unittest.TestCase):
    def test_integrity(self):
        check()
        confirm()

    def test_contact_time(self):
        r = partners(
            [
                plan("a", 100),
                plan("b", 14500),
                plan("c", 28901),
                plan("d", 28901, "stock"),
            ]
        )
        self.assertEqual(
            r, {("a", 100): [], ("b", 14500): ["a"], ("c", 28901): [], ("d", 28901): []}
        )

    def test_same_close_and_self(self):
        r = partners([plan("a", 200), plan("a", 300), plan("b", 300)])
        self.assertEqual(r["a", 300], ["b"])
        self.assertEqual(r["a", 200], [])

    def test_partial_and_missing(self):
        a = bars()
        self.assertIsNone(quarter(a, 2700, 1800, 900))
        self.assertIsNone(quarter(a, 2700, 900, 60))
        self.assertEqual(quarter(a, 2700, 900, 900), (107, 105, 106))
        a[0, 5] = 0
        self.assertIsNone(quarter(a, 2700, 900, 900))

    def test_minute_prefix(self):
        a = np.tile(bars()[0], (15, 1))
        a[:, 0] = np.arange(1800, 2700, 60)
        a[1, 3] = 77
        a[1, 5] = 0
        self.assertEqual(quarter(a, 2700, 900, 60), (107, 105, 106))
        self.assertIsNone(quarter(np.delete(a, 1, axis=0), 2700, 900, 60))

    def test_long_short(self):
        for d in (-1, 1):
            tr = holding(d)
            kind, x = protect(tr, 3.0)
            self.assertEqual(kind, "raised")
            self.assertGreaterEqual(tr.net(x * tr.slip), 3.0)
            self.assertLess(tr.net((x - d * tr.tick) * tr.slip), 3.0)
            self.assertEqual(protect(tr, 1.0), ("ahead", x))

    def test_no_loser_change(self):
        tr = holding()
        tr.mark = -1.0
        self.assertEqual(protect(tr, -0.5), ("red", 90.0))
        self.assertEqual(tr.h.stop, 90.0)

    def test_no_room_or_waiting(self):
        tr = holding()
        self.assertEqual(protect(tr, 6.0)[0], "room")
        tr.h.due = 1800
        self.assertEqual(protect(tr, 2.0)[0], "due")
        tr.h.due = 0
        tr.h.cut = True
        self.assertEqual(protect(tr, 2.0)[0], "due")
        self.assertEqual(tr.h.stop, 90.0)

    def test_same_market_and_pending(self):
        self.assertFalse(
            scenario({"a": holding(), "b": holding(market="stock")}).events
        )
        self.assertFalse(scenario({"a": holding()}).events)
        tr = holding()
        tr.start = 0
        self.assertFalse(scenario({"a": holding(), "b": tr}).events)

    def test_sibling_order(self):
        a = scenario({"a": holding(), "b": holding()}, "together")
        b = scenario({"b": holding(), "a": holding()}, "together")
        self.assertEqual(a.events, b.events)
        self.assertEqual(len(a.events), 2)
        for e in a.events:
            self.assertEqual((e["push"], e["at"], e["action"]), (2700, 3600, "raised"))

    def test_own_and_runner(self):
        self.assertEqual(len(scenario({"a": holding()}, "own").events), 1)
        self.assertFalse(scenario({"a": holding(), "b": holding()}, "runner").events)

    def test_exploratory_stages(self):
        b = Limited({}, NS(bar=900), experiment="stage", quotes={})
        tr = holding()
        self.assertFalse(b.allow(tr, 15299))
        self.assertTrue(b.allow(tr, 15300))
        self.assertEqual(b.target(tr), 0.01)
        tr.h.be = 9000
        self.assertEqual(b.target(tr), 3.0)

    def test_shadow_fields(self):
        d = dict(
            s="X",
            t=100,
            base=499.0,
            nominal_before=1.0,
            reserve_before=0.1,
            verdict="pending",
        )
        self.assertEqual(
            authorize([dict(d, net=100.0)]), authorize([dict(d, net=-1.0)])
        )
        self.assertFalse(authorize([dict(d, verdict="held")]))

    def test_notional_and_reserve_caps(self):
        spec = {"ctVal": "1", "minSz": "0.001", "lotSz": "0.001"}
        p = plan("x", 1)
        for q in (
            Quote(498.0, 447.8, 0.0),
            Quote(498.0, 0.0, 6.0),
            Quote(482.0, 0.0, 0.0),
        ):
            money = capped(p, spec, q, 500.0, 0.0, 0.0)
            self.assertLessEqual(money, q.base)
            self.assertLessEqual(
                size(p, spec, money, 0.0, 0.0)[0],
                size(p, spec, q.base, q.used, q.risk)[0],
            )

    def test_entry_day(self):
        x = batches(
            [dict(start="1695807900", net="1"), dict(start="1695807999", net="-0.1")]
        )
        self.assertEqual(x, [("2023-09-27", 0.9)])

    def test_no_hiding_losses(self):
        r = dict(
            net=2,
            change_net=1,
            ex2=1,
            change_dd=0,
            change_back=0,
            change_worst=0,
            positive_loss=0,
            over=0,
            partial_loss=0,
            shortfall=0,
        )
        p = dict(new_losses=0, worse=0)
        self.assertTrue(strict(r, r, p))
        self.assertFalse(strict(r, r, dict(p, worse=1)))
        self.assertFalse(strict(dict(r, shortfall=1), r, p))
        self.assertFalse(strict(dict(r, ex2=0), r, p))
