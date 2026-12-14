import unittest
from dataclasses import replace

import numpy as np

from edge93_signal import Entry
from lock94_trade import Lock, action, check
from swing87_engine import policy


def trade(kind, d=1, step=900, stress=False):
    p = Entry(
        "ETH",
        "crypto",
        d,
        "B",
        1,
        0,
        28800,
        100.0,
        100.0 - d * 10,
        2.0,
        0.2,
        1,
        12,
        98.0,
        2,
        4,
        95.0,
        95.0,
        False,
        False,
        False,
        28800,
        "parent",
        method="bank",
        initial=28800,
        listed=28800,
        first_price=100,
    )
    rule = replace(
        policy("clock", [p], {}),
        bar=step,
        fee=19 if stress else 14,
        slip=5 if stress else 0,
    )
    return Lock(p, rule, 0.01, (2, 2, 1, 200), specs={}, style=kind)


def step(z, k, o, h, l, c, rate=0, v=1):
    t = z.p.t + k * z.h.rule.bar
    z.step(t, np.array([t, o, h, l, c, v], float), rate)


class LockTests(unittest.TestCase):
    def test_specs(self):
        check()

    def test_next_bar_only(self):
        q = trade("first")
        step(q, 0, 100, 103, 99, 102)
        self.assertFalse(q.events)
        step(q, 1, 102, 103, 98, 101)
        self.assertFalse(q.tag)
        self.assertEqual(q.h.stop, 100.3)
        step(q, 2, 102, 105, 100, 104)
        self.assertEqual(q.tag, "stop")
        self.assertAlmostEqual(q.cash, 2 * (0.3 - 0.0014 * 200.3))

    def test_short_and_slippage(self):
        q = trade("first", -1, stress=True)
        step(q, 0, 100, 101, 97, 98)
        step(q, 1, 98, 100, 97, 98)
        self.assertLess(q.h.stop, 100)
        self.assertGreaterEqual(q.net(q.h.stop * q.slip), 0.02)
        self.assertLess(q.net((q.h.stop + 0.01) * q.slip), 0.02)
        step(q, 2, 101, 104, 100, 102)
        self.assertEqual(q.tag, "gap_stop")
        self.assertAlmostEqual(q.h.x, 101 * 1.0005)
        self.assertLess(q.cash, 0)

    def test_missing_minute(self):
        q = trade("first", step=60)
        for i in range(44):
            step(
                q, i, 100 if not i else 102, 103, 101 if i else 99, 102, v=int(i != 20)
            )
        self.assertFalse(q.events)
        step(q, 44, 102, 103, 101, 102)
        self.assertEqual(q.events[0][0], q.p.t + 2700)

    def test_swing_is_causal(self):
        q = trade("swing")
        step(q, 0, 100, 103, 99, 102)
        step(q, 1, 102, 104, 102, 103)
        step(q, 2, 103, 103, 101, 102)
        self.assertFalse(q.events)
        step(q, 3, 102, 106, 102, 105)
        self.assertEqual(q.h.stop, 100.99)
        step(q, 4, 105, 106, 101, 104)
        self.assertFalse(q.tag)

    def test_short_swing(self):
        q = trade("swing", -1)
        step(q, 0, 100, 101, 97, 98)
        step(q, 1, 98, 98, 96, 97)
        step(q, 2, 97, 99, 97, 98)
        step(q, 3, 98, 98, 94, 95)
        self.assertEqual(q.h.stop, 99.01)

    def test_reversal_and_gap(self):
        q = trade("leave")
        step(q, 0, 100, 103, 99, 102)
        step(q, 1, 102, 105, 101, 104)
        step(q, 2, 104, 105, 102, 103)
        step(q, 3, 103, 104, 100, 101)
        self.assertEqual(q.h.due, 32400)
        self.assertFalse(q.tag)
        step(q, 4, 99, 102, 98, 100)
        self.assertEqual(q.h.x, 99)
        self.assertEqual(q.tag, "crossed")

    def test_second_half(self):
        for k, j in (("mid", 48), ("late", 80)):
            q = trade(k)
            step(q, 0, 100, 104, 99, 102)
            for t in range(1, j - 1):
                step(q, t, 102, 104, 101, 102)
            self.assertFalse(q.events)
            step(q, j - 1, 102, 104, 101, 102)
            self.assertEqual(q.events[0][0], q.p.t + j * 900)

    def test_reprice_does_not_loosen(self):
        q = trade("renew")
        step(q, 0, 100, 103, 99, 102)
        step(q, 1, 102, 107, 101, 106)
        x = q.h.stop
        step(q, 2, 106, 107, 102, 102, rate=0.002)
        self.assertGreater(q.h.stop, x)
        y = q.h.stop
        step(q, 3, 102, 105, 101, 104, rate=-0.003)
        self.assertEqual(q.h.stop, y)

    def test_winner_keeps_old_protection(self):
        q = trade("first")
        step(q, 0, 100, 103, 99, 102)
        step(q, 1, 102, 111, 101, 110)
        self.assertTrue(q.h.be)
        self.assertFalse(q.events)

    def test_rule_boundaries(self):
        seq = [
            (104, 105, 101, 104, -1),
            (103, 104, 101, 102, 0),
            (102, 103, 98, 99, -3),
        ]
        self.assertEqual(action("weak", seq, 10)[0], "base")
        self.assertEqual(action("leave", seq, 10)[0], "")
        self.assertEqual(action("half", [(1, 3, 1, 2, 5)], 10)[0], "base")
        self.assertEqual(action("half", [(1, 3, 1, 2, 4.999)], 10)[0], "")
