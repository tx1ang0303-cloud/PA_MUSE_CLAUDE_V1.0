"""Regression checks for the first retest, mirrored structure and one-minute clocks."""

import unittest

import numpy as np

from archive import utc
from retest import assess, funded, scan
from retest_study import reservation
from test_timing import example


def bars(side=1):
    z = np.array(
        [
            [utc("2022-02-05") // 1000 + j * 14400, 104, 107, 102, 105, 1000, j, 0]
            for j in range(24)
        ],
        float,
    )
    z[10, 3] = 95
    z[17, 3] = 100
    z[20, 2] = 110
    z[23, 1:5] = [100, 103, 99, 102]
    if side < 0:
        z[:, 1:5] = 200 - z[:, [1, 3, 2, 4]]
    return z


def study(z):
    return assess(z, "BTC", "crypto", 0.01, owner="system")


def window(side):
    p, _, z = example(side)
    w = np.vstack([z, z.copy()])
    w[15:, 0] += 900
    w[15:, 1:5] = [100, 102, 99, 101]
    w[16, 1:5] = [102, 104, 101, 103.3]
    w[17, 1:5] = [103, 104, 100, 103.1]
    if side < 0:
        w[15:, 1:5] = 200 - w[15:, [1, 3, 2, 4]]
    return p, w


class RetestStructure(unittest.TestCase):
    def test_source_modules(self):
        from retest_minutes import compact
        from retest_prepare import join_base

        self.assertTrue(callable(join_base) and callable(compact))

    def test_reference_scan(self):
        from decimal import Decimal

        from retest_verify import candidates

        for d in (-1, 1):
            z = bars(d)
            (r,) = candidates(z, "new", Decimal(".01"), False)
            actual = study(z)
            for k, v in r.items():
                self.assertEqual(v if isinstance(v, str) else float(v), actual[k])
            z[22, 3 if d == 1 else 2] = 100
            self.assertEqual(list(candidates(z, "new", Decimal(".01"), False)), [])

    def test_no_minute_credit_on_zero_volume(self):
        for d in (-1, 1):
            p, w = window(d)
            w[16, 5] = 0
            self.assertEqual(reservation(p, w, False)[0].hit, p.end + 120)
            self.assertFalse(reservation(p, w, True)[0].hit)

    def test_exact_close_is_not_confirmation(self):
        for d in (-1, 1):
            p, w = window(d)
            w[16, 4] = p.entry
            self.assertEqual(reservation(p, w, True)[0].reason, "weak")

    def test_last_minute_cannot_confirm(self):
        for d in (-1, 1):
            p, w = window(d)
            w[-1, 1:] = w[16, 1:]
            w[16:18, 1:] = w[15, 1:]
            self.assertEqual(reservation(p, w, True)[0].reason, "too_late")

    def test_levels(self):
        for d in (-1, 1):
            z = bars(d)
            r = study(z)
            self.assertEqual((r["side"], r["family"]), (d, "flag"))
            self.assertEqual(
                (r["wave_start"], r["extreme_end"], r["known_at"]),
                (z[17, 0], z[20, 0], z[-1, 0]),
            )
            self.assertEqual(r["target"], 100 + d * 20)
            self.assertAlmostEqual(r["stop"], 100 - d * 1.01)
            self.assertAlmostEqual(r["entry"], 100 + d * 3.01)

    def test_opposing(self):
        z = bars()
        z[10, 3] = 102
        z[8, 2] = 112
        self.assertEqual(study(z)["family"], "lower")
        z[10, 3] = 99
        self.assertEqual(study(z)["family"], "mixed")

    def test_touch_and_recover(self):
        z = bars()
        z[-1, 3] = 100
        self.assertIsNotNone(study(z))
        z[-1, 3] = 100.01
        z[-1, 1] = 100.5
        self.assertIsNone(study(z))
        z[-1, 1:5] = [99, 100.5, 98, 100]
        self.assertIsNone(study(z))

    def test_first_only(self):
        z = bars()
        z[22, 3] = 100
        self.assertIsNone(study(z))

    def test_pivot_requires_strict_low(self):
        z = bars()
        z[16, 3] = 100
        self.assertIsNone(study(z))

    def test_session(self):
        z = bars()
        z[:, 7] = z[-1, 0] + 3600
        z[:21, 7] -= 86400
        self.assertIsNone(assess(z, "AAPL", "stock", 0.01, owner="system"))
        z[:, 7] = z[-1, 0] + 1800
        self.assertIsNone(assess(z, "AAPL", "stock", 0.01, owner="system"))

    def test_corrupt(self):
        z = bars()
        for field, x in ((6, 1), (5, 0), (2, 140)):
            b = z.copy()
            b[8, field] = x
            self.assertIsNone(study(b))
        for owner in ("unknown", "manual", "mixed"):
            with self.assertRaises(ValueError):
                assess(z, "BTC", "crypto", 0.01, owner=owner)
        with self.assertRaises(ValueError):
            study(z[:-1])

    def test_no_future(self):
        z = bars()
        extra = z[-1:].copy()
        extra[:, 0] += 14400
        extra[:, 6] += 1
        extra[:, 2] = 111

        def run(a):
            return list(scan(a, "BTC", "crypto", 0.01, "new"))

        self.assertEqual(run(z), run(np.vstack([z, extra]))[:1])

    def test_funding_coverage(self):
        at = lambda s: utc(s) // 1000
        self.assertFalse(funded(at("2022-01-17")))
        self.assertTrue(funded(at("2022-01-17T08:00")))
        self.assertTrue(funded(at("2022-02-22T16:00") - 74 * 3600))
        self.assertFalse(funded(at("2022-02-22T16:00") - 74 * 3600 + 60))
        self.assertFalse(funded(at("2022-02-26")))
        self.assertTrue(funded(at("2022-02-26T08:00")))


class RetestClocks(unittest.TestCase):
    def test_two_clocks(self):
        for d in (-1, 1):
            p, z = window(d)
            self.assertEqual(reservation(p, z, False)[0].hit, p.end + 60)
            self.assertEqual(reservation(p, z, True)[0].hit, p.end + 120)

    def test_old_stop(self):
        for d in (-1, 1):
            p, z = window(d)
            z[15, 3 if d == 1 else 2] = p.stop
            for c in (True, False):
                pending, _ = reservation(p, z, c)
                self.assertEqual((pending.hit, pending.reason), (0, "broken"))

    def test_tied_minute(self):
        for d in (-1, 1):
            p, z = window(d)
            z[16, 3 if d == 1 else 2] = p.stop
            self.assertEqual(reservation(p, z, False)[0].hit, p.end + 60)
            self.assertEqual(reservation(p, z, True)[0].hit, 0)
