import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np

from channel101_funding import Cushion, check
from channel101_signal import chasing, events, plan, select
from swing87_engine import policy
from test_lock94 import step, trade
from wave71_rank import FOUR


def bars(direction=1):
    x = np.array([[360000 + i * FOUR, 100, 102, 98, 101, 3] for i in range(18)], float)
    for i in range(12, 17):
        x[i, 1:5] = [100 + i - 12, 102 + i - 12, 99 + i - 12, 101.5 + i - 12]
    x[-1, 1:5] = [105, 105.5, 102, 103]
    if direction == -1:
        x[:, 1:5] = 200 - x[:, [1, 3, 2, 4]]
    return x


def detect(x, d=1):
    return list(events(x, np.ones(len(x), bool), d))


class ChannelReview(unittest.TestCase):
    def test_check(self):
        check()

    def test_kind(self):
        x = bars()
        self.assertEqual(detect(x), [(17, "launch", -1)])
        x[7, 1:5] = [100, 104, 99, 103]
        self.assertEqual(detect(x), [(17, "repeat", 7)])
        x[7, 2] = 105.5
        self.assertEqual(detect(x), [(17, "box", -1)])

    def test_probe(self):
        x = bars()
        x[-1, 3] = 103
        self.assertFalse(detect(x))
        x[-1, 3:5] = [101.0, 102.49]
        self.assertFalse(detect(x))
        x[-1, 4] = 102.5
        self.assertTrue(detect(x))

    def test_incomplete(self):
        x = bars()
        for i in range(18):
            ok = np.ones(18, bool)
            ok[i] = False
            self.assertFalse(list(events(x, ok, 1)))
        x[8, 5] = 0
        self.assertFalse(detect(x))

    def test_progress(self):
        x = bars()
        x[13, 3] = x[12, 3]
        self.assertTrue(detect(x))
        x[14, 3] = x[13, 3]
        self.assertFalse(detect(x))

    def test_mirror(self):
        for d in (-1, 1):
            x = bars(d)
            i, k, r = detect(x, d)[0]
            spec = {"tickSz": ".01", "market": "crypto"}
            p = plan("X", spec, x, d, i, k, r, (d * 0.25, 1, 3, 12))
            self.assertEqual(p.t, x[-1, 0] + FOUR)
            self.assertAlmostEqual(p.entry, 100 + d * 5.51)
            self.assertAlmostEqual(p.stop, 100 + d * 1.99)
            self.assertEqual(p.drive, p.t - FOUR)
            x[-1, 2:4] = [100.2, 99.9]
            self.assertIsNone(plan("X", spec, x, d, i, k, r, (d * 0.25, 1, 3, 12)))

    def test_prefix(self):
        x = bars()
        future = x[-1].copy()
        future[0] += FOUR
        future[2] = 700
        self.assertEqual(
            detect(x), [z for z in detect(np.vstack([x, future])) if z[0] < len(x)]
        )
        a = np.repeat(x[:-1], 16, axis=0)
        a[:, 0] = x[0, 0] + np.arange(len(a)) * 900
        p = NS(t=int(x[-1, 0]), side=1)
        self.assertTrue(chasing(p, a))
        self.assertFalse(chasing(p, np.delete(a, -15, axis=0)))
        self.assertFalse(chasing(NS(t=p.t + 100, side=1), a))

    def test_duplicate(self):
        p = trade("bank").p
        q = replace(p, source="launch", score=10.0)
        self.assertEqual(select([p], [q], "plus_launch", set()), [p])
        self.assertEqual(select([p], [q], "avoid", {(p.s, p.t)}), [])
        self.assertEqual(select([p], [q], "rotate", {(p.s, p.t)}), [q])


def locked(d, clock, thin=False):
    p = trade("bank", d).p
    z = Cushion(
        p, policy("clock", [p], {}), 0.01, (2.0, 2.0, 1.0, 200.0), clock=clock, specs={}
    )
    step(z, 0, 100, 101, 99, 100)
    if d == 1:
        step(z, 1, 100, 120.01, 99, 115)
        step(z, 2, 115, 117, 100.35 if thin else 108, 100.4 if thin else 111)
    else:
        step(z, 1, 100, 101, 79.99, 85)
        step(z, 2, 85, 92, 84, 89)
    return z


class FundingReview(unittest.TestCase):
    def test_clock_and_stop(self):
        for d in (-1, 1):
            z = locked(d, "hour")
            x = locked(d, "eight")
            s = locked(d, "small")
            self.assertEqual(z.guards[0][0], z.start + 2700)
            self.assertFalse(x.guards)
            self.assertGreater(d * (z.h.stop - s.h.stop), 0)
            self.assertGreater(d * (s.h.stop - x.h.stop), 0)

    def test_untradeable(self):
        z = locked(1, "hour", True)
        self.assertFalse(z.guards[0][-1])
        self.assertEqual(z.h.stop, z.guards[0][1])
        self.assertFalse(z.h.due)

    def test_debit_and_slippage(self):
        for d in (-1, 1):
            z = locked(d, "hour")
            step(z, 3, 100 + d * 7, 112, 88, 100, rate=0.002 * d)
            self.assertGreater(z.cash, z.half_net)
            self.assertEqual(z.tag, "protected")
            g = locked(d, "hour")
            step(g, 3, 100 - d * 2, 112, 88, 100, rate=0.002 * d)
            self.assertLess(g.cash, g.half_net)
            self.assertEqual(g.tag, "gap_stop")

    def test_debit_larger_than_allowance(self):
        z = locked(1, "hour")
        step(z, 3, 111, 112, 90, 100, rate=0.006)
        self.assertLess(z.cash, z.half_net)
        self.assertEqual(z.tag, "protected")


if __name__ == "__main__":
    unittest.main()
