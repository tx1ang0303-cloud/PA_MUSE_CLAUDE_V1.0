import unittest
from dataclasses import replace

import numpy as np

from follow73_data import Breakout
from trend70_data import START
from value75_panel import rank
from value75_run import changes
from value75_signals import N, check, grade, legs, reward


def case(side=1):
    p = Breakout(
        "A",
        "crypto",
        side,
        "B",
        1,
        START,
        START,
        100,
        100 - side * 2,
        1.7,
        side * 0.2,
        2,
        23,
        100 - side,
    )
    a = np.array([[START + 900 * (i - N), 97, 99, 95, 98, 2] for i in range(N)], float)
    a[-16:, 1:5] = [98.5, 99.99, 98.1, 99.8]
    if side < 0:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    return p, a


def tr(name, net):
    return {
        "s": name,
        "side": 1,
        "origin": START,
        "start": START + 900,
        "fill": 100,
        "tag": "stop",
        "net": net,
    }


class Filters(unittest.TestCase):
    def test_supplement(self):
        from value75_more import check as check_more
        from value75_more import keep

        check_more()
        r = grade(*case(), 0.01)
        self.assertFalse(keep(r, "drive") or keep(r, "split"))
        self.assertTrue(keep(replace(r, m="stock"), "split"))
        self.assertFalse(keep(replace(r, m="stock"), "drive"))
        for m in ("crypto", "stock"):
            p = replace(r, m=m, pushes=2, wave=False)
            self.assertTrue(keep(p, "drive") and keep(p, "split"))
            self.assertFalse(keep(p, "wave"))

    def test_lock(self):
        check()
        r = grade(*case(), 0.01)
        self.assertTrue(r.keep("ref"))
        with self.assertRaises(ValueError):
            r.keep("tuned")

    def test_symmetric(self):
        for d in (-1, 1):
            p, a = case(d)
            r = grade(p, a, 0.01)
            self.assertTrue(r.space and r.firm and r.both and r.wave)
            self.assertEqual(r.unit_target, 100 + d * 3)
            self.assertEqual((r.entry, r.stop, r.score), (p.entry, p.stop, p.score))

    def test_late_bar(self):
        p, a = case()
        a[:, 0] += 900
        with self.assertRaises(ValueError):
            grade(p, a, 0.01)

    def test_gaps(self):
        p, a = case()
        a[11, 0] -= 900
        with self.assertRaises(ValueError):
            grade(p, a, 0.01)

    def test_nearest(self):
        for d in (1, -1):
            p, a = case(d)
            col = 2 if d > 0 else 3
            a[16 * 22, col] = 100 + d * 1.207
            a[16 * 12, col] = 100 + d * 2.7
            x = grade(p, a, 0.01)
            self.assertAlmostEqual(x.unit_target, 100 + d * 1.2)
            self.assertFalse(x.space or x.both)
            self.assertTrue(x.firm)

    def test_retested(self):
        p, a = case()
        a[16 * 17, 2] = 100.1
        a[16 * 40, 2] = 102.99
        self.assertEqual(grade(p, a, 0.01).unit_target, 102.99)

    def test_two_r(self):
        p, a = case()
        a[-86, 3] = 90
        self.assertEqual(grade(p, a, 0.01).unit_target, 104)

    def test_net(self):
        for d in (-1, 1):
            r, l = reward(100, 100 - d * 2, 100 + d * 2, d)
            self.assertLess(r, 2)
            self.assertGreater(l, 2)

    def test_previous_close(self):
        p, a = case()
        a[-2, 4] = 99
        y = grade(p, a, 0.01)
        self.assertTrue(y.space)
        self.assertFalse(y.firm or y.both)

    def test_turnover(self):
        p, a = case()
        a[-2, 5] = 0
        self.assertFalse(grade(p, a, 0.01).firm)

    def test_clearance(self):
        p, a = case()
        a[-1, 4] = 99.42
        self.assertFalse(grade(p, a, 0.01).firm)
        a[-1, 4] = 99.44
        self.assertTrue(grade(p, a, 0.01).firm)

    def test_two_legs(self):
        h = np.array([5, 6, 7, 6, 6, 8, 7, 6, 7, 9])
        l = np.array([1, 2, 3, 2, 3, 4, 3, 2, 3])
        self.assertEqual(legs(h, l), 2)
        l[4] = 1
        self.assertEqual(legs(h, l), 1)

    def test_not_confirmed(self):
        self.assertEqual(legs(np.array([2, 3, 4, 5, 4]), np.array([1, 2, 2, 3])), 0)

    def test_liquidity(self):
        a = np.array([[START + i * 900, 0, 0, 0, 0, 2] for i in range(96)], float)
        data = {"A": (a, None), "B": (a.copy(), None), "C": (a.copy(), None)}
        data["B"][0][:, 5] = 3
        specs = {s: {"market": "stock" if s == "C" else "crypto"} for s in data}
        r = rank(data, specs)
        self.assertEqual([r[s, START + 86400] for s in data], [2, 1, 1])
        self.assertNotIn(("B", START), r)

    def test_pnl(self):
        old = [tr("A", 1), tr("B", -3), tr("C", -1)]
        new = [tr("C", -2), tr("D", -0.5)]
        _, z = changes(old, new, {(s, START, 1) for s in ("C", "D")})
        self.assertEqual(
            (
                z["forgone"],
                z["avoided"],
                z["worse"],
                z["new_loss"],
                z["fixed_gain"],
                z["other"],
                z["gain"],
            ),
            (1, 3, 1, 1, 2, -1.5, 0.5),
        )
