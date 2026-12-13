"""Unit cases for a one-time grace period on discretionary trims."""

import unittest

from minute import walk
from rebound import Rebound
from stage_exit import Stages
from test_follow import scenario
from test_timing import T


class Pause(unittest.TestCase):
    def start(self, d=1, delay=15, mark=1.1, price=1, stop=2):
        p = Rebound(delay, d, 100 - 1.2 * d, 0.01)
        s = Stages(d, 100, 2, 100 - 1.2 * d, 0.01, 0.0007, "reserve", overlay="staged")
        s.cut_signal = s.last = T
        s.pending = True
        p.last = 100 - d * mark
        cut, level = p.opening(
            s, T, 100 - d * price, 100, 1, None, 0, 0.07, 0, 100 - d * stop
        )
        return p, s, cut, level

    def test_guard_mirror(self):
        for d in (1, -1):
            p, s, cut, h = self.start(d)
            self.assertFalse(cut)
            self.assertTrue(p.waiting)
            self.assertEqual(s.reduced, 0)
            self.assertAlmostEqual(h, 100 - 1.45 * d)
            self.assertGreater(d * (2 * h - p.previous - p.price), 0.0)

    def test_invalid_premise(self):
        self.assertTrue(self.start(mark=1.25)[2])
        self.assertTrue(self.start(price=1.25)[2])

    def test_no_clearance(self):
        self.assertTrue(self.start(stop=1.1)[2])

    def test_gap_and_terminal(self):
        p, s, _, h = self.start()
        info = p.result(T + 60)
        self.assertEqual(info["wait_reason"], "exit")
        self.assertFalse(p.waiting)

    def test_weak_then_timeout(self):
        for delay in (15, 30):
            p, s, _, h = self.start(delay=delay)
            for j in range(1, delay + 1):
                p.closed(T + 60 * j, 99.3, -1, None, s)
                r, st = p.opening(s, T + 60 * j, 99.3, 100, 1, None, 0, 0.07, 0, h)
                self.assertEqual(r, j == delay)
                self.assertEqual(st, h)
            self.assertEqual(p.reason, "timeout")
            self.assertEqual(s.reduced, T + delay * 60)

    def test_structure_break(self):
        p, s, _, h = self.start()
        p.closed(T + 60, 98.7, -1, None, s)
        self.assertTrue(p.opening(s, T + 60, 99, 100, 1, None, 0, 0.07, 0, h)[0])
        self.assertEqual(p.reason, "broken")

    def test_green_at_open(self):
        p, s, _, h = self.start()
        self.assertFalse(p.opening(s, T + 60, 100.5, 100, 1, None, 0, 0.07, 0, h)[0])
        self.assertEqual(p.reason, "recovered_open")

    def test_no_repeat(self):
        p, s, _, h = self.start()
        p.closed(T + 60, 100.5, 0.1, None, s)
        self.assertFalse(p.waiting)
        s.pending = True
        s.cut_signal = T + 900
        self.assertTrue(p.opening(s, T + 900, 99, 100, 1, None, 0, 0.07, 0, h)[0])
        self.assertEqual(p.start, T)
        self.assertEqual(p.reason, "recovered_close")

    def test_manual_and_unsupported(self):
        with self.assertRaises(ValueError):
            Rebound(60, 1, 100, 0.01)
        p, b = scenario()
        with self.assertRaises(ValueError):
            walk(
                p,
                p.partial,
                0.01,
                b[15:],
                {},
                "swing",
                owner="manual",
                order="capped",
                hours=72,
                funding_guard=True,
                premise=102,
                stage_rule="reserve",
                overlay="staged",
                not_before=T,
                wait_minutes=15,
            )

    def test_target_precedes_deferred_trim(self):
        p, s, _, _ = self.start()
        p.closed(T + 60, 101, 0.5, T, s)
        self.assertEqual(p.reason, "target")
        self.assertFalse(s.pending)

    def test_bounce_only_after_close(self):
        for d in [1, -1]:
            p, s, _, h = self.start(d)
            p.take_bounce = True
            p.closed(T + 60, p.price + d * 0.1, -0.8, None, s)
            self.assertFalse(
                p.opening(s, T + 60, p.price + d * 0.3, 100, 1, None, 0, 0.07, 0, h)[0]
            )
            p.closed(T + 120, p.price + d * 0.3, -0.6, None, s)
            self.assertTrue(
                p.opening(s, T + 120, p.price + d * 0.1, 100, 1, None, 0, 0.07, 0, h)[0]
            )
            self.assertEqual(
                (p.done, s.reduced, p.reason), (T + 120, T + 120, "bounce")
            )

    def test_no_trim_if_green_on_rebound(self):
        p, s, _, h = self.start()
        p.take_bounce = True
        p.closed(T + 60, 99.8, -0.2, None, s)
        self.assertFalse(p.opening(s, T + 60, 101, 100, 1, None, 0, 0.07, 0, h)[0])
        self.assertEqual(p.reason, "recovered_open")
        self.assertEqual(s.reduced, 0)

    def test_only_fifteen_for_bounce(self):
        with self.assertRaises(ValueError):
            Rebound(30, 1, 100, 0.01, take_bounce=True)
