import unittest
from types import SimpleNamespace

from archive import utc
from lock_depth import Execution
from lock_guard import PreSale
from lock_study import cash_weeks
from test_edge import simulate


class Locks(unittest.TestCase):
    def push(self, g, t, c, op=None, entry=100.0, paid=0.0, reserve=0.0, old=None):
        op = c if op is None else op
        if old is None:
            old = 100.0 - g.d * 5
        return g.observe(
            t, 0, (op, max(c, op) + 0.1, min(c, op) - 0.1, c), entry, paid, reserve, old
        )

    def test_covered_both_sides_and_fee(self):
        for side in (1, -1):
            g = PreSale("instant", side, 100, 1, 0.01)
            stop = self.push(g, 60, 100 + side * 1.3, paid=0.1, reserve=0.1)
            net = side * (stop - 100) - 0.0019 * (stop + 100) - 0.1
            self.assertGreaterEqual(net, 0.15)
            self.assertLess(net, 0.161)
            self.assertEqual(g.changed, 60)
            self.assertEqual(self.push(g, 120, 100 + side * 1.4, old=stop), stop)

    def test_receipts_never_arm(self):
        g = PreSale("instant", 1, 100, 1, 0.01)
        self.assertEqual(self.push(g, 60, 100.7, paid=-10), 95)
        self.assertEqual(self.push(g, 120, 100.95, reserve=0.2), 95)
        self.assertEqual(g.armed, 0)

    def test_no_weakening(self):
        g = PreSale("instant", 1, 100, 1, 0.01)
        self.assertEqual(self.push(g, 60, 103, old=102), 102)
        self.assertEqual(g.changed, 0)

    def test_prior_closed_bars_long_short(self):
        for side in (1, -1):
            g = PreSale("reject", side, 100, 1, 0.01)
            for t in range(60, 900, 60):
                self.push(g, t, 100 + side * 1.5)
            self.assertEqual(g.armed, 60)
            self.assertEqual(g.activated, 0)
            self.push(g, 900, 100 + side * 0.7, 100 + side * 1.6)
            self.assertEqual(g.activated, 900)
            self.assertEqual(g.changed, 900)

    def test_no_formation_over_missing_minute(self):
        g = PreSale("reject", 1, 100, 1, 0.01)
        for t in range(60, 900, 60):
            if t != 480:
                self.push(g, t, 102)
        self.push(g, 900, 100.0, 102.0)
        self.assertEqual(g.activated, 0)

    def test_no_early_use_of_swing(self):
        g = PreSale("reject", 1, 100, 1, 0.01)
        for t in range(60, 660, 60):
            self.push(g, t, 100.3)
        self.push(g, 660, 101.0)
        for t in range(720, 900, 60):
            self.push(g, t, 100.9)
        self.push(g, 900, 99.0, 101.0)
        self.assertEqual(g.armed, 660)
        self.assertEqual(g.activated, 0)

    def test_invalid_observation(self):
        g = PreSale("instant", 1, 100, 1, 0.01)
        for price in (float("nan"), 0, -1):
            with self.assertRaises(ValueError):
                self.push(g, 60, price)
        self.push(g, 60, 101)
        with self.assertRaises(ValueError):
            self.push(g, 60, 101)
        with self.assertRaises(ValueError):
            PreSale("reject", True, 100, 1, 0.01)

    def test_manual_excluded(self):
        for mode in ("instant", "reject"):
            with self.assertRaises(ValueError):
                simulate(overlay=mode, owner="manual")


class Books(unittest.TestCase):
    def setUp(self):
        self.p = SimpleNamespace(
            key="k", market="stock", symbol="X", side=1, expiry=1200
        )
        self.e = dict(
            key="k",
            entry_time=600,
            exit_end=840,
            first=0,
            half=102.0,
            entry=101.0,
            trim=660,
            trim_px=99.0,
            reason="stop",
            final_px=98.0,
            unit=3.0,
            carry_r=0.01,
        )
        self.q = {}
        for leg, t in [("entry", 600), ("trim", 660), ("exit", 780)]:
            self.q["k", "reject", leg] = {
                250: dict(
                    symbol="X",
                    at=t * 1000 + 500,
                    last=t * 1000 + 240,
                    snapshot=t * 1000,
                    changes=2,
                    bids=[[99.0, 1.0], [98.0, 1.0]],
                    asks=[[100.0, 1.0], [101.0, 1.0]],
                )
            }
        self.exec = Execution(self.q, "reject", 14, 250)

    def test_sweep_and_debit(self):
        r = self.exec(self.p, self.e, 2)
        self.assertEqual([x["qty"] for x in self.exec.log], [2, 1, 1])
        self.assertEqual(r["entry"], 100.5)
        self.assertEqual(r["trim_px"], 99.0)
        self.assertAlmostEqual(r["net_r"], (-1.5 - 0.0014 * 199.5) / 3 - 0.01)
        self.assertEqual(self.e["entry"], 101.0)

    def test_missing_exit_invalidates(self):
        self.q["k", "reject", "exit"][250]["bids"] = [[98.0, 0.01]]
        with self.assertRaises(ValueError):
            self.exec(self.p, self.e, 2)

    def test_decline_expired(self):
        self.p.expiry = 600
        self.assertIsNone(self.exec(self.p, self.e, 2))
        self.assertEqual(self.exec.log[0]["status"], "late")

    def test_do_not_round_through_limit(self):
        self.e["entry"] = 100.5
        self.assertIsNone(self.exec(self.p, self.e, 2))
        self.assertEqual(self.exec.log[0]["status"], "insufficient")
        self.assertEqual(len(self.exec.log), 1)

    def test_stale_entry(self):
        self.q["k", "reject", "entry"][250].update(last=599000, snapshot=599000)
        self.assertIsNone(self.exec(self.p, self.e, 2))
        self.assertEqual(self.exec.log[0]["status"], "stale")

    def test_exit_cannot_disappear_when_stale(self):
        self.q["k", "reject", "exit"][250].update(last=779000, snapshot=779000)
        with self.assertRaises(ValueError):
            self.exec(self.p, self.e, 2)

    def test_backwards_book(self):
        self.q["k", "reject", "entry"][250]["at"] = 599999
        with self.assertRaises(ValueError):
            self.exec(self.p, self.e, 2)

    def test_new_panel_not_padded(self):
        first = utc("2025-02-01") // 1000
        self.assertEqual(len(cash_weeks([dict(time=first, change=2.0)], "added")), 48)
        with self.assertRaises(ValueError):
            cash_weeks([dict(time=first - 1, change=2.0)], "added")
