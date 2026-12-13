"""Offline edge cases for linked orders, time alignment and peer signals."""

import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from cluster89_engine import Cluster, Links, choose, gate, pearson, returns
from cluster89_post import check, classify, picks
from failure85_signal import Position
from swing87_engine import policy
from test_swing87 import T, plan
from test_triangle88 import plans


def tape():
    a = np.ones((685, 6))
    a[:, 0] = T - 169 * 3600 + np.arange(len(a)) * 900
    a[:, 4] = 100 + np.cos(np.arange(len(a)) / 8)
    return a


def fixture(arm="pair", rho=0.70):
    ps = [plan(s) for s in "ABCDEF"]
    for p in ps:
        p.m = "stock"
    specs = {
        p.s: {"lotSz": "0.01", "minSz": "0.01", "tickSz": "0.1", "ctVal": "0.1"}
        for p in ps
    }
    links = SimpleNamespace(compare=lambda p, q: (168, rho))
    book = Cluster(
        specs,
        policy("clock", ps, {}),
        trade_type=Position,
        arm=arm,
        links=links,
        counts=Counter(),
    )
    return book, ps


class TestExposure(unittest.TestCase):
    def test_protocol(self):
        check()

    def test_no_future(self):
        a = tape()
        x = returns(a, T)
        self.assertEqual(np.isfinite(x).sum(), 168)
        a[a[:, 0] >= T, 4] = 1e10
        np.testing.assert_array_equal(x, returns(a, T))
        self.assertTrue(np.isnan(returns(a[:0], T)).all())

    def test_gaps(self):
        a = tape()
        a[a[:, 0] == T - 900, 5] = 0
        self.assertTrue(np.isnan(returns(a, T)[-1]))
        self.assertTrue(np.isnan(returns(np.delete(tape(), 674, axis=0), T)[-1]))

    def test_paired_returns(self):
        x = np.arange(50.0)
        self.assertEqual(pearson(x[:47], x[:47]), (47, None))
        self.assertEqual(pearson(x, x * 0), (50, None))
        y = x.copy()
        y[0] = np.nan
        x[-1] = np.nan
        self.assertEqual(pearson(x, y), (48, 1.0))

    def test_cached_sign(self):
        l = Links({s: (tape(),) for s in "AB"})
        self.assertAlmostEqual(l.compare(plan("A"), plan("B"))[1], 1)
        self.assertAlmostEqual(l.compare(plan("B", -1), plan("A"))[1], -1)

    def test_pending_and_replace(self):
        b, ps = fixture()
        for p in ps[:3]:
            b.admit(p)
        self.assertEqual(set(b.live), set("AB"))
        ps[2].score += 1
        b.admit(ps[2])
        self.assertEqual(set(b.live), set("BC"))

    def test_budget_refusal_keeps_old(self):
        b, ps = fixture()
        for p in ps[:2]:
            b.admit(p)
        ps[2].score += 1
        b.specs["C"]["minSz"] = "100000"
        b.admit(ps[2])
        self.assertEqual(set(b.live), set("AB"))
        self.assertEqual(b.reasons["budget"], 1)
        self.assertEqual(len(b.log), 2)

    def test_unknown(self):
        b, ps = fixture(rho=None)
        for p in ps[:3]:
            b.admit(p)
        self.assertEqual(set(b.live), set("AB"))
        ps[3].m = "crypto"
        b.admit(ps[3])
        self.assertEqual(set(b.live), set("ABD"))

    def test_filled(self):
        state = {s: {"filled": True, "link": True, "score": 0} for s in "AB"}
        self.assertEqual(
            choose(plan("C"), state, "pair", False, True), ("overlap", None)
        )
        self.assertEqual(choose(plan("A"), state, "pair", False, True), ("held", None))

    def test_scaled_only_new(self):
        b, ps = fixture("ladder")
        b.admit(ps[0])
        old = b.live["A"].risk
        for p in ps[1:]:
            b.admit(p)
        self.assertEqual(len(b.live), 5)
        self.assertEqual(old, b.live["A"].risk)
        for i, s in enumerate("ABCDE", 1):
            self.assertLessEqual(b.live[s].risk, 1.25 / i + 1e-9)

    def test_locked(self):
        state = [{"link": True, "locked": k, "red": False} for k in (False, True)]
        self.assertTrue(gate("protected", state, False))
        self.assertFalse(gate("pair", state, False))
        state[0]["red"] = True
        self.assertFalse(gate("loss", state, False))


class TestPeer(unittest.TestCase):
    def selected(self, extra=(), rho=0.8):
        a, b = plans()
        ideas = [a, b, *extra]
        tags = classify(ideas, SimpleNamespace(compare=lambda p, q: (168, rho)))
        return {
            k: [p.source for p in z if p.s == a.s]
            for k, z in picks(ideas, tags).items()
        }

    def test_no_later_confirmation(self):
        a, b = plans()
        out = self.selected([replace(a, s="B", t=b.t, origin=b.t)])
        self.assertEqual(out["tandem"], ["retest"])
        self.assertEqual(out["reverse"], ["break"])

    def test_unknown_does_not_confirm(self):
        a, _ = plans()
        out = self.selected([replace(a, s="B")], None)
        self.assertEqual(out["tandem"], ["break"])
        self.assertEqual(out["aligned"], ["retest"])

    def test_known(self):
        a, _ = plans()
        out = self.selected([replace(a, s="B")])
        self.assertEqual(out["aligned_pair"], ["break"])
        self.assertEqual(out["reverse"], ["retest"])

    def test_matching_origin(self):
        a, b = plans()
        self.assertTrue(all(not g for g in picks([b], {}).values()))
        self.assertEqual(
            self.selected([replace(a, m="crypto", s="B")])["tandem"], ["retest"]
        )
