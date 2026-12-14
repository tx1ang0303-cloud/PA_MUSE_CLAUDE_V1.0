import unittest

import numpy as np

from ride96_trade import Ride, check, follows
from test_lock94 import step, trade


def setup(v, d=1, stress=False):
    ref = trade("bank", d, stress=stress)
    return Ride(
        ref.p,
        ref.h.rule,
        0.01,
        (2, 2, 1, 200),
        specs={},
        style="bank",
        variant=v,
        feed=np.empty((0, 6)),
    )


class TestRide(unittest.TestCase):
    def test_commit(self):
        check()

    def test_no_retroactive_target(self):
        z = setup("far")
        step(z, 0, 100, 103, 99, 102)
        step(z, 1, 102, 141, 101, 137)
        self.assertEqual(z.tag, "target")
        self.assertEqual(z.h.x, 140)
        self.assertEqual(z.trigger, 0)

    def test_remainder(self):
        z = setup("far")
        step(z, 0, 100, 103, 99, 102)
        step(z, 1, 102, 124, 101, 121)
        self.assertEqual(z.fraction, 0.5)
        self.assertEqual(z.h.final, 160)
        step(z, 2, 123, 142, 121, 140)
        self.assertFalse(z.tag)
        step(z, 3, 140, 161, 138, 155)
        self.assertEqual(z.h.x, 160)

    def test_stop_first(self):
        z = setup("high")
        step(z, 0, 100, 103, 99, 102)
        step(z, 1, 101, 146, 88, 132)
        self.assertEqual(z.tag, "stop")
        self.assertFalse(z.trigger)

    def test_net_short(self):
        z = setup("high", -1, True)
        step(z, 0, 100, 101, 98, 99)
        step(z, 1, 99, 99, 68, 69, 0.0005)
        self.assertEqual(z.h.final, 40)
        self.assertGreaterEqual(z.net(z.h.stop * z.slip), z.peak * 0.75)
        step(z, 2, 87, 88, 80, 86)
        self.assertEqual(z.tag, "gap_stop")
        self.assertLess(z.cash, z.peak * 0.75)

    def test_competing_clocks(self):
        for v in ("guard", "late", "base", "wave"):
            z = setup(v)
            step(z, 0, 100, 102, 99, 101)
            for j in range(1, 92):
                step(z, j, 106, 108, 105, 107)
            self.assertEqual(bool(z.trigger), v in ("guard", "late"))
            self.assertEqual(z.h.rule.timeout, 259200 if v == "late" else 86400)
            for j in range(92, 96):
                step(z, j, 106, 108, 105, 107)
            self.assertEqual(bool(z.tag), v != "late")

    def test_loss_and_zero_volume(self):
        for c, v in ((99, 1), (107, 0)):
            z = setup("late")
            step(z, 0, 100, 102, 99, 101)
            for j in range(1, 92):
                step(z, j, c, c + 1, c - 1, c, v=v if j == 91 else 1)
            self.assertFalse(z.trigger)
            self.assertEqual(z.h.stop, 90)

    def test_future_ignored(self):
        a = np.array(
            [[900 * i, 100 + i, 102 + i, 99 + i, 101 + i, 1] for i in range(17)], float
        )
        a[16, 1:] = 0
        self.assertTrue(follows(a, 14460, 1))
        self.assertFalse(follows(a, 14460, -1))
        a[7, 5] = 0
        self.assertFalse(follows(a, 14460, 1))
        self.assertFalse(follows(a[1:], 14460, 1))
