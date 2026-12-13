"""Synthetic signed paths, closed-bar boundaries and state precedence."""

import unittest
from types import SimpleNamespace

import numpy as np

from regime79_signal import ARMS, STATES, N, check, classify, gate
from trend70_data import START


def path(flat=False):
    a = np.empty((N, 6))
    a[:, 0] = START - 900 * np.arange(N, 0, -1)
    a[:, 5] = 1
    for i in range(19):
        v = 20 if flat and i != 18 else 20 + 2 * i
        a[16 * i : 16 * i + 16, 1:5] = v, v + 2, v - 1, v + 1.5
    return a


def state(a, short=False, pushes=2):
    if short:
        a = a.copy()
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    p = SimpleNamespace(
        side=(-1 if short else 1),
        level=min(a[:-16, 3]) if short else max(a[:-16, 2]),
        origin=START,
        pushes=pushes,
    )
    return classify(p, a)


class Regime(unittest.TestCase):
    def test_mirror(self):
        check()
        a = path()
        x = state(a)
        self.assertEqual((x.regime, x.votes), ("strong", 5))
        self.assertEqual(x, state(a, True))

    def test_balance(self):
        a = path(True)
        a[:-16, 4] = 20
        self.assertEqual(state(a).regime, "balance")
        a[:-16, 4] = 21
        self.assertEqual(state(a).regime, "ordinary")

    def test_range_alone(self):
        a = path()
        a[-16:, 1:5] = 56, 68, 55, 67
        self.assertEqual(state(a).regime, "strong")
        a[-16:, 4] = 62
        self.assertEqual(state(a).regime, "rejection")
        self.assertEqual(state(a, True), state(a))
        self.assertNotEqual(state(a, pushes=1).regime, "rejection")
        a[:16, 5] = 0
        self.assertEqual(state(a).regime, "unknown")

    def test_adverse_close(self):
        a = path()
        a[-16:, 1:5] = 56, 66, 55, 65
        a[-2, 1:5] = 65, 66, 65, 66
        a[-1, 1:5] = 66, 66, 63, 64
        self.assertEqual(state(a).regime, "rejection")
        a[-1, 5] = 0
        self.assertEqual(state(a).regime, "unknown")

    def test_boundaries(self):
        a = path()
        a[-16:, 1:5] = 56, 61, 55, 59
        self.assertEqual(state(a).regime, "rejection")
        a[-16:, 2] = 60.99
        self.assertNotEqual(state(a).regime, "rejection")

    def test_missing_or_future(self):
        a = path()
        for i, b in enumerate((a[1:], a.copy(), a.copy(), a.copy())):
            if i == 1:
                b[67, 0] += 900
            if i == 2:
                b[62, 1] = np.nan
            if i == 3:
                b[23, 5] = -1
            with self.assertRaises(ValueError):
                state(b)
        a[:, 0] += 900
        with self.assertRaises(ValueError):
            state(a)

    def test_grid(self):
        expected = (
            "guard guard guard guard guard",
            "first first first first first",
            "guard guard guard skip skip",
            "guard guard test skip skip",
            "guard first test skip skip",
            "first guard test skip skip",
        )
        for arm, row in zip(ARMS, expected, strict=True):
            self.assertEqual([gate(arm, k) for k in STATES], row.split())
        with self.assertRaises(ValueError):
            gate("guard", "missing")
