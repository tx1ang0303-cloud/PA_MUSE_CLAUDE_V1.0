import unittest
from dataclasses import replace

import numpy as np

from climax98_lag import choose, history
from climax98_signal import check, events, merge, setup
from test_lock94 import trade
from wave71_rank import DAY, FOUR, midnight


def sample(seq, d=1, previous=False):
    rows = [[98, 100, 96, 98] for _ in range(18)]
    if previous:
        rows[14] = [98, 104, 97, 103]
    rows += [[100, 110, 100, 109], *seq]
    vals = np.array([[(i + 30) * FOUR, *r, 10] for i, r in enumerate(rows)], float)
    if d < 0:
        vals[:, 1:5] = 200 - vals[:, [1, 3, 2, 4]]
    return vals


R = [109, 109, 101, 102]
P = [102, 109.5, 102, 107]
T = [107, 108, 99, 100]
D = [109, 114, 106, 112]


def collect(x, d=1):
    return [r for r in events(x, x[:, 5] > 0, d) if r[2] == 18]


class TestClimax(unittest.TestCase):
    def test_frozen(self):
        check()

    def test_mirror(self):
        for prev in (True, False):
            for d in (1, -1):
                x = sample([R, P, T], d, prev)
                z = collect(x, d)
                self.assertEqual(
                    [t[1] for t in z], ["double" if prev else "single", "cl_retest"]
                )
                self.assertEqual(z[0][3], 14 if prev else -1)
                p = setup(
                    "A",
                    {"market": "stock", "tickSz": "0.01"},
                    x,
                    d,
                    z[-1],
                    (0.2 * d, 1, 4, 12),
                )
                self.assertEqual(p.side, -d)
                self.assertAlmostEqual(p.stop, 109.51 if d > 0 else 90.49)
                self.assertAlmostEqual(p.entry, 98.99 if d > 0 else 101.01)

    def test_prefix(self):
        x = sample([R, P, T])
        self.assertEqual(collect(x[:19]), [])
        self.assertEqual(collect(x[:20]), collect(x)[:1])
        self.assertEqual(collect(x[:21]), collect(x)[:1])
        x[-1, 2] = 120
        self.assertEqual(len(collect(x)), 1)

    def test_continuation(self):
        self.assertEqual(collect(sample([D]))[0][1], "drive")
        self.assertFalse(collect(sample([D], previous=True)))
        self.assertFalse(collect(sample([[109, 114, 105, 112]])))

    def test_gap(self):
        x = sample([R, P, T])
        x[8, 5] = 0
        self.assertFalse(collect(x))

    def test_stop_priority_source(self):
        a = trade("bank").p
        p = replace(a, source="retest")
        b = replace(a, source="cl_retest", score=a.score + 1)
        self.assertEqual(merge([p], [b], "add_cl_retest"), [p])
        self.assertEqual(merge([p], [b], "cl_retest"), [b])
        with self.assertRaises(ValueError):
            merge([b], [], "base")

    def test_roll(self):
        dt = 200 * DAY
        seq = [
            {"end": dt - i * DAY, "net": n}
            for i, n in [
                (0, 99),
                (-1, 80),
                (90, 1),
                (91, 50),
                (10, -1),
                (2, 4),
                (6, 2),
                (3, 1),
            ]
        ]
        self.assertEqual(history(seq, dt)["rank"], 3)
        self.assertEqual(history(seq[:-1], dt)["rank"], 0)
        seq[-1]["net"] = -8
        self.assertEqual(history(seq, dt)["rank"], 0)

    def test_tie(self):
        p = replace(trade("bank").p, source="single")
        q = replace(p, s="B", source="double")
        x = {midnight(p.initial): {"single": 1, "double": 1}}
        self.assertEqual(choose([], [p, q], x, "best"), [q])
        self.assertEqual(len(choose([], [p, q], x, "all")), 2)
