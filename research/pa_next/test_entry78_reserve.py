import unittest
from dataclasses import replace

import numpy as np

from entry78_reserve import Filtered, check, mirror
from entry78_signal import ARMS, BAR, Entry, Position
from test_entry78 import breach, breakout, mock, pop, up
from trend70_data import START
from wave71_rank import DAY

spec = {"tickSz": 0.01, "lotSz": 0.01, "minSz": 0.01, "ctVal": 1}


def runseries(rows, extra=False):
    names = list("ABCDEF" if extra else "A")
    cases = {arm: [] for arm in ARMS}
    data = {}
    specs = {}
    for i, s in enumerate(names):
        p = replace(mock(), s=s, score=10.0 - i)
        raw = rows + [up] * (96 - len(rows))
        a = np.array([[START + j * BAR, *v, 1.0] for j, v in enumerate(raw)])
        data[s] = a, np.empty((0, 2))
        specs[s] = spec
        cases["guard"].append(p)
        cases["cancel"].append(p)
        if not extra or i > 0:
            cases["first"].append(replace(p, t=p.t + BAR))
    return mirror(
        cases, data, data, specs, {s: {} for s in names}, {}, START, START + DAY
    )


class ReserveTests(unittest.TestCase):
    def test_hash(self):
        check()

    def test_no_backdated(self):
        b = runseries([breakout, pop])
        self.assertEqual(len(b["guard"].trades), 1)
        self.assertEqual(len(b["first"].trades), 0)

    def test_precedence(self):
        b = runseries([pop, breakout])
        x = b["guard"].trades[0]
        z = b["first"].trades[0]
        self.assertEqual(x["start"], START + BAR)
        self.assertEqual(x["net"], z["net"])
        self.assertEqual(x["lots"], z["lots"])

    def test_fifth_slot_not_reused(self):
        b = runseries([pop, breakout], True)
        self.assertEqual(b["guard"].maxslots, 5)
        self.assertEqual({t["s"] for t in b["first"].trades}, set("BCDE"))

    def test_cancellation(self):
        b = runseries([breach, breakout])
        self.assertFalse(b["cancel"].trades)
        self.assertEqual(b["cancel"].reasons["withdraw"], 1)

    def test_do_not_resize(self):
        p = mock()
        c = Position(p, Entry(), 0.01, (1.0, 1.0, 1.0, 102.0))
        f = Filtered({"A": spec}, Entry())
        f.settled = 100
        f.offer(START, c, p)
        self.assertFalse(f.live)
        self.assertEqual(f.reasons["budget"], 1)

    def test_own_freeze(self):
        p = mock()
        c = Position(p, Entry(), 0.01, (1.0, 1.0, 1.0, 102.0))
        f = Filtered({"A": spec}, Entry())
        f.frozen = True
        f.offer(START, c, p)
        self.assertFalse(f.live)
        self.assertEqual(f.reasons["paused"], 1)

    def test_same_priority_withdrawal(self):
        p = mock()
        c = Position(p, Entry(), 0.01, (1.0, 1.0, 1.0, 102.0))
        f = Filtered({"A": spec}, Entry())
        f.offer(START, c, p)
        f.sync({}, START + BAR)
        self.assertFalse(f.live)
        self.assertEqual(f.reasons["reference"], 1)
