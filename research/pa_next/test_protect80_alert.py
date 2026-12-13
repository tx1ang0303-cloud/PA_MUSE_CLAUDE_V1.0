import unittest
from dataclasses import replace

from protect80_alert import Alert, Trial, verify
from test_protect80 import P, feed, setup
from trend70_data import START


def build(action="confirm", d=1, bar=900):
    return Alert(
        replace(P, side=d, stop=100 - 2 * d, level=100 - 0.2 * d),
        Trial(choice="trail", action=action, bar=bar),
        0.01,
        (100, 1, 1, 100),
    )


class TestAlerts(unittest.TestCase):
    def test_first_touch_recovery(self):
        verify()
        for d in (1, -1):
            h = build(d=d)
            setup(h)
            self.assertEqual(h.stop, h.p.stop)
            feed(h, 7, 101, 101.2, 100.5, 100.9)
            self.assertEqual(h.status, "recovered")
            feed(h, 8, 100.8, 101, 100, 100.2)
            self.assertFalse(h.sent)
            self.assertEqual(h.stop, h.p.stop)

    def test_only_next_real_open(self):
        for d in (1, -1):
            h = build(d=d)
            setup(h)
            feed(h, 7, 101, 101.1, 100.5, 100.55)
            self.assertTrue(h.sent)
            self.assertEqual(h.q, 1)
            feed(h, 8, volume=0)
            self.assertEqual(h.q, 1)
            feed(h, 9, 100.2, 101, 100, 100.7)
            self.assertEqual(h.tag, "crossed")
            self.assertAlmostEqual(h.x, 100 + 0.2 * d)
            self.assertEqual(h.ledger()["sent"], START + 7200)

    def test_hard_stop(self):
        h = build()
        setup(h)
        feed(h, 7, 101, 101.2, 97, 100.5)
        self.assertEqual(h.tag, "stop")
        self.assertEqual(h.x, 98)
        self.assertFalse(h.sent)

    def test_preemption(self):
        h = build()
        setup(h)
        feed(h, 7, 101, 102.2, 100.5, 100.55)
        self.assertEqual(h.status, "cancel")
        self.assertTrue(h.be)
        self.assertFalse(h.sent)

    def test_controls(self):
        for kind, c, expected in (
            ("wait", 100.95, True),
            ("green", 100, False),
            ("green", 100.42, True),
            ("confirm", 100, True),
        ):
            h = build(kind)
            setup(h)
            feed(h, 7, 101, 101.3, 99.9, c)
            self.assertEqual(bool(h.sent), expected)

    def test_minute_decision(self):
        from test_protect80 import bars, push

        for gap in (0, 107):
            h = build(bar=60)
            for j in range(15):
                feed(h, j)
            for k, r in enumerate([*bars, push], 1):
                for j in range(15):
                    feed(h, k * 15 + j, *r)
            for t in range(105, 120):
                self.assertFalse(h.sent)
                feed(h, t, 101, 101.2, 100.5, 100.55, volume=int(t != gap))
            self.assertEqual(h.status, "cancel" if gap else "sent")
