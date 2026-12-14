import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np

from slots99_book import Slots, check, propose, rank
from slots99_isolate import envelope, minimum
from slots99_limits import DAY, STEP, allowance, periods, summarize
from test_lock94 import trade
from trend70_data import day


def plan(s="A", kind="double", value=2.0, side=1):
    return replace(trade("bank", side).p, s=s, source=kind, score=value)


def hold(s, value=1.0, kind="parent", start=0):
    return NS(p=plan(s, kind, value), start=start, risk=0.1, nominal=5.0)


class SlotsReview(unittest.TestCase):
    def test_priority(self):
        check()
        p = plan()
        self.assertLess(
            rank(p, "both").score, rank(plan("S", "parent", 0.01), "both").score
        )
        self.assertEqual(rank(p, "quota"), p)
        self.assertEqual(rank(p, "yield"), rank(replace(p, score=0.1), "yield"))

    def test_cost(self):
        for d in (1, -1):
            p = plan(side=d)
            e = 100 + d * 0.05
            s = (100 - d * 12) * (1 - d * 0.0005)
            v = 100 + 20 * d
            self.assertAlmostEqual(
                rank(p, "yield").score,
                (d * (v - e) - 0.0019 * (v + e)) / (d * (e - s) + 0.0019 * (s + e)),
            )

    def test_minimum(self):
        self.assertEqual(
            minimum(plan(), {"minSz": "0.03", "lotSz": "0.02", "ctVal": "1"})[
                "min_lots"
            ],
            0.08,
        )

    def test_replace_single(self):
        q = hold("B", 1, "double")
        self.assertEqual(propose({"B": q}, plan(), True), (q, ""))
        self.assertEqual(propose({"B": q}, plan(value=1), True), (q, "priority"))
        self.assertEqual(propose({"B": q, "A": hold("A")}, plan(), True), (None, "cap"))

    def test_no_forced_sell(self):
        q = hold("B", 1, "double", 1)
        self.assertEqual(propose({"B": q}, plan(), True), (None, "cap"))
        self.assertEqual(propose({"B": q}, plan("B"), True), (None, "held"))
        live = {s: hold(s, start=1) for s in "BCDEF"}
        self.assertEqual(propose(live, plan(), False), (None, "full"))
        live["F"] = hold("F")
        self.assertEqual(propose(live, plan(), False), (live["F"], ""))

    def test_preflight(self):
        for ct in ("1", ".001"):
            q = hold("B", 1, "double")
            b = Slots.__new__(Slots)
            b.live = {"B": q}
            b.decisions = {}
            b.rule = NS(delay=0, replace=True)
            b.frozen = False
            b.quota = True
            b.maxslots = 1
            b.equity = b.settled = 500
            b.specs = {"A": {"minSz": "1", "lotSz": "1", "tickSz": ".01", "ctVal": ct}}
            b.reasons = Counter()
            b.log = []
            b.trade_type = lambda p, rule, tick, z: NS(
                p=p, start=0, risk=z[2], nominal=z[3]
            )
            b.admit(plan())
            if ct == "1":
                self.assertEqual(b.reasons["budget"], 1)
                self.assertIs(b.live["B"], q)
                self.assertFalse(b.log)
            else:
                self.assertEqual(set(b.live), {"A"})
                self.assertEqual([x["action"] for x in b.log], ["replace", "pending"])


class PricesReview(unittest.TestCase):
    def setUp(self):
        t = day("2024-02-01")
        self.t = t
        a = np.array([[t + STEP * i, 100, 102, 99, 101, 1] for i in range(290)], float)
        a[287, 5] = 0
        a[287, 2] = 999
        a[288, 2:4] = 110, 80
        a[289, 2] = 999
        f = np.array(
            [[t, -0.99], [t + STEP, -0.01], [t + STEP * 2, 0.02], [a[-1, 0], -0.99]]
        )
        self.tape = {"A": (a, f)}
        self.r = {
            "s": "A",
            "t": t,
            "start": t,
            "u": 2,
            "fill": 100,
            "source": "parent",
            "state": "stop",
            "side": 1,
        }

    def test_symmetric(self):
        for d, win in ((1, 22.2), (-1, 44.4)):
            end = self.t + 290 * STEP
            v, cut, gaps = allowance(dict(self.r, side=d), self.tape, end)
            self.assertAlmostEqual(v, win)
            self.assertEqual((cut, gaps), (end - STEP, 0))
            until, h = envelope(*self.tape["A"], STEP, end, 100, self.t, d, 2)
            self.assertAlmostEqual(h, v)
            self.assertEqual(until, cut)

    def test_local(self):
        self.assertEqual(allowance(self.r, self.tape, self.t), (0, 0, 0))
        self.assertEqual(allowance(self.r, self.tape, self.t + STEP)[0], 4)
        z = next(
            iter(
                summarize(
                    [
                        dict(self.r, t=self.t - 1),
                        self.r,
                        dict(self.r, start=self.t + STEP),
                    ],
                    "calendar",
                    self.t,
                    self.t + STEP,
                    self.tape,
                )
            )
        )
        self.assertEqual((z["signals"], z["fills"], z["allowance"]), (2, 1, 4))

    def test_missing(self):
        a, f = self.tape["A"]
        self.assertEqual(
            allowance(self.r, {"A": (np.delete(a, 1, axis=0), f)}, self.t + 290 * STEP)[
                2
            ],
            1,
        )

    def test_leap(self):
        ts = list(periods(self.t, self.t + 30 * DAY))
        self.assertEqual(
            ts,
            [
                ("rolling", self.t, self.t + 30 * DAY),
                ("calendar", self.t, self.t + 29 * DAY),
            ],
        )


if __name__ == "__main__":
    unittest.main()
