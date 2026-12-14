import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np

from boost92_daily import patch as stitch
from boost92_size import Account, Ticket, amount, attempt, check, proposal
from boost92_trade import Position


class Tests(unittest.TestCase):
    def setUp(self):
        self.spec = {"minSz": "0.2", "lotSz": "0.1", "ctVal": "0.1", "tickSz": "0.01"}
        self.c = Obj(
            d=1,
            u=1.0,
            nominal=100.0,
            risk=1.0,
            fee=0.0014,
            halfstop=109.0,
            carry=0.01,
            tick=0.01,
            part=0,
            h=Obj(
                be=1,
                stop=100.4,
                e=100.0,
                R=10.0,
                first=120.0,
                last=111.0,
                rule=Obj(bar=900),
                due=0,
                cut=False,
            ),
            start=900,
            tag="",
            mark=10.0,
        )
        self.t = 7200
        self.r = [7200, 111.0, 113.0, 110.0, 112.0, 10.0]

    def test_protocol(self):
        check()

    def test_lots(self):
        self.assertEqual(amount(self.spec, 0.01999), (0.0, 0.0))
        self.assertEqual(amount(self.spec, 0.02999)[0], 0.2)
        self.assertEqual(amount(self.spec, 0.03)[0], 0.3)

    def test_budget(self):
        c = self.c
        x = proposal(c, self.spec, self.t, 0.5)
        self.assertIsNotNone(x)
        ok = attempt(c, self.spec, x, self.t, self.r, 0, 0.5)
        self.assertEqual(ok, "filled")
        self.assertGreater(x.before / 2 + 1e-9, x.shock)
        self.assertLessEqual(x.shock, c.risk)
        self.assertLessEqual(x.entry * x.units, c.nominal)
        self.assertGreater(x.entry, self.r[1])
        self.assertEqual(x.paid, c.carry)
        self.assertLessEqual(x.lots, x.proposed)

    def test_short(self):
        c = self.c
        c.d = -1
        c.halfstop = 91.0
        c.h.first, c.h.last, c.h.stop = 80.0, 89.0, 99.6
        x = proposal(c, self.spec, self.t, 0.5)
        self.assertIsNotNone(x)
        self.assertEqual(
            attempt(
                c, self.spec, x, self.t, [self.t, 89.0, 91.0, 88.0, 90.0, 1.0], 0, 0.5
            ),
            "filled",
        )
        self.assertLess(x.entry, 89.0)
        self.assertGreater(x.before / 2 + 1e-9, x.shock)

    def test_adverse_funding(self):
        x = proposal(self.c, self.spec, self.t, 0.5)
        self.assertEqual(
            attempt(self.c, self.spec, x, self.t, self.r, 0.02, 0.5), "funding"
        )
        self.assertFalse(x.units)

    def test_funding_no_growth(self):
        x = proposal(self.c, self.spec, self.t, 0.25)
        self.assertEqual(
            attempt(self.c, self.spec, x, self.t, self.r, -0.03, 0.25), "filled"
        )
        self.assertLessEqual(x.lots, x.proposed)

    def test_gaps(self):
        for px in [108.0, 109.5, 111.1, 120.0]:
            x = proposal(self.c, self.spec, self.t, 0.5)
            self.assertEqual(
                attempt(self.c, self.spec, x, self.t, [self.t, px, 0, 0, 0, 1], 0, 0.5),
                "open",
            )
        x = proposal(self.c, self.spec, self.t, 0.5)
        self.assertEqual(
            attempt(self.c, self.spec, x, self.t, None, 0, 0.5), "no_trade"
        )

    def test_no_cushion(self):
        self.c.halfstop = 102.0
        self.assertIsNone(proposal(self.c, self.spec, self.t, 0.5))

    def test_room(self):
        self.c.h.last = 119.99
        self.assertIsNone(proposal(self.c, self.spec, self.t, 0.5))

    def test_joint_reservation(self):
        pending = [Ticket(status="request") for _ in range(3)]
        positions = {
            i: Obj(leg=x, nominal=100.0, c=Obj(nominal=100.0), risk=0.4)
            for i, x in enumerate(pending)
        }
        b = Account({}, None, trade_type=Position)
        b.live = positions
        with patch("boost92_size.Journal.step"):
            Account.step(b, 0, {}, {}, {}, False)
            self.assertTrue(
                all(x.status == "account" and x.reserved == 600 for x in pending)
            )
            b.frozen = True
            for x in pending:
                x.status = "request"
            Account.step(b, 0, {}, {}, {}, False)
            self.assertTrue(all(x.status == "frozen" for x in pending))

    def test_no_add_after_sale_or_cut(self):
        for attr in ("part", "cut", "be", "due", "mark"):
            c = self.c
            target = c if attr in ("part", "mark") else c.h
            old = getattr(target, attr)
            setattr(target, attr, 0 if attr in ("be", "mark") else 1)
            p = Obj(arm="press", leg=Ticket(), c=c, prev=None, rows=[], pull=0)
            Position.inspect(p, 7200, self.r)
            self.assertFalse(p.leg.signal)
            setattr(target, attr, old)

    def test_daily_overlap(self):
        a = np.arange(96 * 12.0).reshape(96, 12)
        extra = {("LTC", "2022-02-" + str(i)): a.copy() for i in range(25, 29)}
        self.assertEqual(len(stitch(extra, "LTC", "2022-02", a)), 384)
        extra["LTC", "2022-02-25"][0, 1] += 0.01
        with self.assertRaises(ValueError):
            stitch(extra, "LTC", "2022-02", a)
