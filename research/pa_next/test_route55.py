"""Timing, geometry, owner and control regressions for PA55."""

import unittest
from types import SimpleNamespace

import numpy as np

from route_review import reconstruct
from route_signal import (
    BASE,
    EXIT,
    NAMES,
    admissions,
    context,
    manifest,
    pivots,
    routes,
    scenarios,
)

T = 7200


def sample(side=1):
    prev = np.array(
        [[3600, 9, 12, 8, 11, 1], [4500, 10, 14, 9, 13, 1], [5400, 10, 14, 9, 12, 1]],
        dtype=float,
    )
    lows = [12, 9, 8, 10, 11, 10, 9, 11, 12]
    highs = [14, 13, 12, 14, 15, 14, 12, 14, 18]
    bars = []
    for i, (l, h) in enumerate(zip(lows, highs, strict=True)):
        for j in range(5):
            bars.append([4500 + len(bars) * 60, l + 1, h, l, h - 1, 1])
    bars = np.array(bars, dtype=float)
    if side == -1:
        for d in [prev, bars]:
            d[:, 1:5] = 30 - d[:, [1, 3, 2, 4]]
    return prev, bars, side, T, 10 if side == 1 else 20


def mark(**args):
    return dict(
        {
            "key": "a",
            "stamp": T,
            "rank": 6,
            "family": "continuation",
            "breakout": 1,
            "second": 0,
            "both": 0,
            "positive": 1,
            "pressure": 0,
            "impulse": 1,
            "structure": 0,
        },
        **args,
    )


class Geometry(unittest.TestCase):
    def test_both_sides(self):
        for d in [1, -1]:
            prev, b, side, t, level = sample(d)
            got = context(prev, b, side, t, level, owner="system")
            self.assertEqual(
                got,
                {
                    "impulse": 1,
                    "pressure": 0,
                    "active": 1,
                    "structure": 1,
                    "turns": "2 4 6",
                },
            )
            self.assertEqual(
                reconstruct(SimpleNamespace(end=t, side=d), prev, b, level),
                tuple(got.values()),
            )

    def test_owner(self):
        for x in ["manual", "unknown", "mixed", None]:
            with self.assertRaises(ValueError):
                context(*sample(), owner=x)

    def test_no_future(self):
        prev, b, *args = sample()
        for field in [0, 1]:
            y = b.copy()
            y[-1, field] = T
            with self.assertRaises(ValueError):
                context(prev, y, *args, owner="system")
        with self.assertRaises(ValueError):
            context(prev, b[1:], *args, owner="system")

    def test_null_interval(self):
        prev, b, *args = sample()
        b[0, 5] = 0
        r = context(prev, b, *args, owner="system")
        self.assertEqual((r["structure"], r["active"], r["turns"]), (0, 0, ""))

    def test_no_entry_on_touch_only(self):
        prev, b, *args = sample()
        b[-1, 4] = 15
        self.assertEqual(context(prev, b, *args, owner="system")["structure"], 0)

    def test_adverse(self):
        prev, b, *args = sample()
        prev[:, 1:5] = np.array([[13, 14, 11, 12], [12, 13, 9, 10], [10, 11, 6, 8]])
        r = context(prev, b, *args, owner="system")
        self.assertEqual((r["pressure"], r["impulse"]), (1, 0))

    def test_outside_resets(self):
        self.assertEqual(
            pivots([12, 11, 10, 12, 16, 13, 12, 11, 10], [10, 9, 7, 8, 6, 8, 8, 8, 8]),
            [],
        )

    def test_worse_second_low(self):
        prev, b, *args = sample()
        b[31, 3] = 6
        self.assertFalse(context(prev, b, *args, owner="system")["structure"])


class Admissions(unittest.TestCase):
    def test_policy(self):
        manifest()
        self.assertEqual(len(list(scenarios())), 2 * len(NAMES) - 1)
        self.assertEqual(set(routes(mark(), raw=False)), set(NAMES))

    def test_impulse(self):
        q = routes(mark(), raw=False)
        self.assertTrue(q["split"])
        self.assertFalse(q[BASE])
        self.assertFalse(routes(mark(impulse=0), raw=False)["split"])

    def test_mirror(self):
        q = mark(family="rejection", second=1, breakout=0)
        self.assertTrue(routes(q, raw=False)["turn_only"])
        self.assertFalse(routes(dict(q, pressure=1), raw=False)["split"])
        self.assertFalse(routes(mark(family="rejection"), raw=False)["turn_only"])

    def test_strict(self):
        q = routes(mark(second=1, both=1, impulse=0), raw=False)
        self.assertTrue(q[BASE] and q["split"])
        self.assertFalse(q["strict"])

    def test_no_prior(self):
        q = routes(mark(positive=0, structure=1), raw=False)
        self.assertEqual([v for v in q if q[v]], ["independent"])
        self.assertFalse(
            any(routes(mark(positive=0, structure=1, pressure=1), raw=False).values())
        )

    def test_separate_pool_and_time(self):
        flags = [mark(), mark(key="b", rank=13), mark(key="c", stamp=T - 900)]
        for pool, k in [("primary", "a"), ("reserve", "b")]:
            x = admissions(flags, "both", pool, T)
            self.assertEqual(x["split"], {k})
            for trial in EXIT:
                self.assertEqual(
                    x[trial],
                    x[
                        {"split": "split", "strict": "strict", "turn": "turn_only"}[
                            trial.split("_")[0]
                        ]
                    ],
                )

    def test_unclassified(self):
        with self.assertRaises(ValueError):
            routes(mark(family="missing"), raw=False)


if __name__ == "__main__":
    unittest.main()
