import unittest
from dataclasses import replace

from recover100_cooldown import Cooldown, Extension, check
from recover100_trade import decide
from swing87_engine import policy
from test_lock94 import step, trade
from wave71_rank import FOUR


def fixture(variant="half", d=1, defended=False, positive=True, stress=False):
    p = trade("bank", d).p
    rule = policy("clock", [p], {"fee": 19, "slip": 5} if stress else {})
    z = Extension(p, rule, 0.01, (2, 2, 1, 200), specs={}, variant=variant)
    prev = 100
    for i in range(48):
        close = 100 + d * (
            1 if i == 1 and positive else -6 if defended and 15 <= i <= 16 else -1
        )
        step(z, i, prev, max(prev, close) + 0.1, min(prev, close) - 0.1, close)
        prev = close
    return z


class ReversalTests(unittest.TestCase):
    def test_source(self):
        check()
        self.assertEqual(decide("half", 3 * FOUR, 1, 2, ""), "half")
        self.assertFalse(decide("half", 3 * FOUR, 1, 1, ""))
        self.assertFalse(decide("late", 3 * FOUR, 1, 2, ""))
        self.assertFalse(decide("late", 6 * FOUR, 1, 2, ""))
        self.assertFalse(decide("whole", 3 * FOUR, 1, 2, "defense"))
        self.assertEqual(decide("combined", 3 * FOUR, 1, 2, "defense"), "rest")
        self.assertFalse(decide("half", 3 * FOUR, 0, 2, ""))

    def test_variants(self):
        for v in ("base", "defense", "late"):
            self.assertIsNone(fixture(v).order)
        for v in ("wait", "whole", "half", "wait_half"):
            self.assertIsNone(fixture(v, positive=False).order)
        for v in ("wait_any", "any"):
            self.assertTrue(fixture(v, positive=False).order)

    def test_tick_and_mirror(self):
        for d in (1, -1):
            z = fixture("whole", d, stress=True)
            posted, _, x = z.order
            self.assertEqual(posted, z.start + 3 * FOUR)
            self.assertLess(z.net(x - d * 0.01), 0.1)
            self.assertGreaterEqual(z.net(x), 0.1 - 1e-8)
            step(z, 48, 100, max(x, 100), min(x, 100), 100)
            self.assertFalse(z.hit)
            y = x + d * 0.01
            step(z, 49, 100, max(y, 100), min(y, 100), y)
            self.assertEqual(z.action, "whole")
            self.assertEqual(z.tag, "recovery")
            self.assertEqual(z.h.x, x)
            self.assertEqual(z.fraction, 0)

    def test_stop_wins(self):
        for v in ("whole", "half"):
            z = fixture(v)
            step(z, 48, 99, 102, 89, 101)
            self.assertEqual(z.ties, 1)
            self.assertFalse(z.action)
            self.assertEqual(z.h.x, 90)
            self.assertFalse(z.part)

    def test_posting_bar_cannot_fill(self):
        z = fixture()
        self.assertFalse(z.part)
        step(z, 48, 99, 102, 98, 101)
        self.assertEqual(z.action, "half")
        self.assertEqual(z.fraction, 0.5)
        self.assertGreater(z.h.stop, 100)
        step(z, 49, 101, 102, 99, 100)
        self.assertGreaterEqual(z.cash, z.half_net)
        self.assertEqual(z.ledger()["trim"], "rebound")

    def test_reversal_on_same_candle(self):
        z = fixture()
        step(z, 48, 99, 101, 98, 99)
        self.assertTrue(z.h.due)
        self.assertGreater(z.half_net, 0)
        self.assertFalse(z.tag)
        step(z, 49, 98, 99, 97, 98)
        self.assertEqual(z.tag, "crossed")
        self.assertLess(z.cash, 0)

    def test_funding_before_execution(self):
        z = fixture("wait")
        x = z.order[2]
        expected = z.net(x) - 0.001 * z.u * z.h.last
        step(z, 48, 99, 102, 98, 100, rate=0.001)
        self.assertAlmostEqual(z.cash, expected)

    def test_defense(self):
        z = fixture("defense", defended=True)
        self.assertEqual(z.reason, "defense")
        self.assertEqual(z.fraction, 0.5)
        self.assertTrue(z.order)
        self.assertGreater(z.order[2], 106)
        step(z, 48, 99, 109, 98, 100)
        self.assertEqual(z.action, "rest")
        self.assertGreater(z.cash, 0.0)
        self.assertEqual(z.h.q, 0.0)

    def test_timeout_and_no_print(self):
        z = fixture()
        for i in range(48, 64):
            step(z, i, 99, 101, 98, 99, v=0)
        self.assertFalse(z.order)
        step(z, 64, 99, 101, 98, 99)
        self.assertFalse(z.hit)

    def test_expire_and_replace(self):
        z = fixture("whole")
        prev = z.order[0]
        for i in range(48, 64):
            step(z, i, 99, 100, 98, 99)
        self.assertEqual(z.order[0], prev + FOUR)
        self.assertEqual(len(z.offers), 2)

    def test_independent_deadline(self):
        p = trade("bank").p
        spec = {"lotSz": "1", "minSz": "1", "tickSz": "0.01", "ctVal": "0.001"}
        b = Cooldown(
            {p.s: spec, "X": spec},
            policy("clock", [p], {}),
            trade_type=lambda *args: Extension(*args, specs={}, variant="wait"),
            variant="wait",
        )
        b.until[p.s] = p.t + 900
        b.admit(p)
        self.assertEqual(b.decisions[p.s, p.t]["verdict"], "cooldown")
        self.assertFalse(b.frozen)
        b.admit(replace(p, s="X"))
        b.admit(replace(p, t=p.t + 900))
        self.assertEqual(len(b.live), 2)


if __name__ == "__main__":
    unittest.main()
