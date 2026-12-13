"""Focused PA54 causal protection and leverage regressions."""

import unittest
from types import SimpleNamespace

import numpy as np

from fade_guard import FadeGuard, safe_price
from fade_leverage import observed, quantity


def guard(mode, d=1):
    return FadeGuard(
        "fade_" + mode,
        SimpleNamespace(end=900, entry=100, side=d, partial=100 + 5 * d),
        0.01,
    )


def close(g, m, stop=None, left=1.0, sold=False):
    t = g.last + 60
    g.bar(t, m, 1)
    g.candle(t, m, m, m, m)
    return g.close(
        t + 60,
        m,
        100,
        2.5 if sold else 0,
        152.5 if left == 0.5 else 100,
        0,
        0,
        left,
        sold,
        stop or 100 - 5 * g.side,
    )


class Guards(unittest.TestCase):
    def test_thin(self):
        for d, level in ((1, 100.29), (-1, 99.72)):
            g = guard("thin", d)
            self.assertEqual(close(g, 100 + 0.35 * d), level)
            self.assertEqual(g.moves[0][:3], [960, 960, "thin"])

    def test_loss(self):
        g = guard("always")
        self.assertEqual(close(g, 99), 95)
        self.assertEqual(close(g, 100.29), 95)
        self.assertFalse(g.moves)

    def test_half(self):
        g = guard("mid")
        self.assertEqual(close(g, 102.49), 95)
        self.assertEqual(close(g, 102.50), 100.29)
        self.assertEqual(close(g, 103, 101), 101)

    def test_fade(self):
        g = guard("pull")
        self.assertEqual(close(g, 101), 95)
        self.assertEqual(close(g, 100.5), 100.29)

    def test_delayed(self):
        g = guard("delay")
        self.assertEqual(close(g, 100.35), 95)
        self.assertEqual(close(g, 99), 95)
        self.assertEqual(g.discards, 1)
        self.assertEqual(close(g, 101), 95)
        self.assertEqual(close(g, 101), 100.29)
        self.assertEqual(g.moves[0][:2], [1080, 1140])

    def test_tail(self):
        g = guard("tail")
        close(g, 104)
        self.assertFalse(g.moves)
        self.assertGreater(close(g, 106, left=0.5, sold=True), 103)
        self.assertEqual(g.moves[-1][2], "tail")

    def test_no_tail_on_trim(self):
        g = guard("tail")
        close(g, 106, left=0.5)
        self.assertFalse(g.moves)

    def test_charges(self):
        for d in (-1, 1):
            px = safe_price(100, d, 0.01, 0.1, 0.02)

            def net(price, d=d):
                return d * (price - 100) - 0.19 - 0.0024 * price - 0.12

            self.assertGreaterEqual(net(px), 0)
            self.assertLess(net(px - 0.01 * d), 0)
            self.assertEqual(
                safe_price(100, d, 0.01, -0.1, 0.02), safe_price(100, d, 0.01, 0, 0.02)
            )

    def test_no_volume(self):
        g = guard("always")
        g.bar(900, 105, 0)
        with self.assertRaises(ValueError):
            g.candle(900, 105, 105, 105, 105)

    def test_refuse_unknown(self):
        with self.assertRaises(ValueError):
            guard("manual")

    def test_stricter(self):
        self.assertEqual(close(guard("safe"), 103), 100.44)
        self.assertEqual(close(guard("late"), 103), 95)


class Capital(unittest.TestCase):
    def test_even_lots(self):
        self.assertEqual(quantity(0.10, 0.01, 50, 20), 0.24)
        self.assertEqual(quantity(32, 1, 30, 20), 48)
        self.assertEqual(quantity(32, 1, 50, 0), 32)
        self.assertEqual(quantity(32, 1, 5, 1), 160)
        for args in [(32, 1, 5, 20), (1, 1, 50, 17), (0, 1, 50, 20)]:
            with self.assertRaises(ValueError):
                quantity(*args)

    def test_mae(self):
        a = np.array(
            [
                [60, 100, 112, 92, 100, 1],
                [120, 100, 106, 97, 100, 1],
                [180, 100, 111, 94, 100, 0],
                [240, 100, 120, 83, 100, 1],
            ],
            dtype=float,
        )
        tape = SimpleNamespace(prices=lambda *_: (a, []))
        e = {
            "entry_time": 60,
            "exit_end": 300,
            "entry": 100,
            "side": 1,
            "final_px": 96,
            "symbol": "X",
            "first": 0,
            "trim": 0,
        }
        self.assertEqual(observed(tape, e), (0.03, 0.04))
        self.assertEqual(observed(tape, dict(e, side=-1)), (0.06, 0.06))
        self.assertEqual(observed(tape, dict(e, first=120)), (0, 0))
        self.assertEqual(observed(tape, dict(e, trim=180)), (0.03, 0.03))


if __name__ == "__main__":
    unittest.main()
