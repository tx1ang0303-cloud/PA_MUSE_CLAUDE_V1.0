"""Peer vote timing, independence, concentration and strict thresholds."""

import unittest
from types import SimpleNamespace

import numpy as np

from peers86_signal import Peer, admit, category, check, concentration, scan, votes
from peers86_verify import restore
from wave71_rank import DAY, FOUR

T = FOUR * 25


def panel(d=1):
    a = np.empty((401, 6))
    a[:, 0] = np.arange(401) * 900
    a[:, 1:] = [100, 101, 99, 100, 5]
    a[23 * 16 : 24 * 16, 1:] = [100, 105, 99, 103, 1]
    a[24 * 16 : 25 * 16, 1:] = [102, 107, 101, 106, 1]
    if d < 0:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    return a


class TestPeerContext(unittest.TestCase):
    def test_hash(self):
        check()

    def test_sides(self):
        for d in (1, -1):
            a = panel(d)
            expected = Peer("A", T, d, 1, 100 + d, 100 + 3 * d, 100 + 6 * d)
            self.assertEqual(list(scan("A", a, {T})), [expected])
            self.assertEqual(
                list(restore(a, {T})), [(T, d, 1, 100 + d, 100 + 3 * d, 100 + 6 * d)]
            )

    def test_as_of(self):
        a = panel()
        b = list(scan("A", a[:400], {T}))
        a[400, 1:] = [1, 8000, 0.5, 8000, 9000]
        self.assertEqual(list(scan("A", a, {T})), b)

    def test_no_current_break(self):
        a = panel()
        a[23 * 16 : 24 * 16, 1:] = [100, 101, 99, 100, 5]
        self.assertEqual(list(scan("A", a, {T})), [])

    def test_last_break_only(self):
        a = panel()
        a[19 * 16 : 20 * 16, 1:] = [100, 102, 99, 101.5, 5]
        self.assertEqual(list(scan("A", a, {T})), [Peer("A", T, 1, 1, 102, 103, 106)])
        a[23 * 16 : 24 * 16, 1:] = [100, 104, 99, 102, 5]
        self.assertEqual(list(scan("A", a, {T})), [Peer("A", T, 1, 5, 101, 101.5, 106)])

    def test_six_and_seven(self):
        for i in (17, 18):
            a = panel()
            a[23 * 16 : 24 * 16, 1:] = [100, 101, 99, 100, 5]
            a[i * 16 : (i + 1) * 16, 1:] = [100, 102, 99, 101.5, 5]
            self.assertEqual([v.age for v in scan("A", a, {T})], [] if i == 17 else [6])

    def test_missing_turnover(self):
        for sl in (slice(16, 32), slice(399, 400)):
            a = panel()
            a[sl, 5] = 0
            self.assertEqual(list(scan("A", a, {T})), [])
            self.assertEqual(list(restore(a, {T})), [])

    def test_no_stale_extremum(self):
        a = panel()
        a[60, 2] = 10000
        a[60, 5] = 0
        self.assertEqual(next(scan("A", a, {T})).level, 101)

    def test_gap_never_bridged(self):
        a = panel()
        b = np.vstack([a[:1], np.delete(a, 280, axis=0)])
        b[0, 0] = -900
        self.assertEqual(list(scan("A", b, {T})), [])
        self.assertEqual(list(restore(b, {T})), [])

    def test_majorities(self):
        self.assertEqual(category(2, 0, 0), "sparse")
        self.assertEqual(category(4, 2, 1), "mixed")
        self.assertEqual(category(4, 4, 2), "mixed")
        self.assertEqual(category(3, 1, 0), "failed")
        self.assertEqual(category(3, 3, 2), "follow")

    def test_exclusion_direction_staleness(self):
        q = [
            Peer(s, T, 1, 1, 100, 101, x)
            for s, x in zip("ABCD", [102, 100, 99, 101], strict=True)
        ]
        panel0 = {("stock", T, 1): q, ("stock", T - DAY, 1): q[:2], ("crypto", T, 1): q}
        p = SimpleNamespace(s="A", side=1, m="stock", t=T)
        x = votes(p, panel0)
        self.assertEqual(
            (x["own_n"], x["own"], x["own_advanced"], x["stale_n"]), (3, "failed", 0, 1)
        )
        self.assertFalse(admit(x, "veto"))
        self.assertTrue(admit(x, "lag"))
        self.assertTrue(admit(x, "failed"))
        p.s = "SOXS"
        self.assertEqual(votes(p, panel0)["opposite_n"], 4)
        p.s = "UVXY"
        self.assertEqual(votes(p, panel0)["own_n"], 0)

    def test_budget_filter(self):
        label = {
            "own": "mixed",
            "own_n": 4,
            "own_held": 2,
            "opposite": "follow",
            "stale": "mixed",
        }
        self.assertTrue(admit(label, "veto"))
        for k in ("outside", "rival", "combined", "lead", "failed", "follow"):
            self.assertFalse(admit(label, k))

    def test_concentration_tz(self):
        rows = [
            {"start": t, "net": n, "side": d}
            for t, n, d in [
                (DAY - 28801, 4, 1),
                (DAY - 28800, 4, -1),
                (DAY - 28799, 1, -1),
            ]
        ]
        c = concentration(rows)
        self.assertEqual(c["best_date"], "1970-01-02")
        self.assertEqual((c["entry_days"], c["exday"], c["short_net"]), (2, 4, 5))
        self.assertEqual(concentration([])["exday"], 0)
