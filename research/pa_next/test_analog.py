"""Guard the timestamp, denominator, reservation identity and sizing boundaries."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from account import choose
from allocation import Request
from analog import (
    LAG,
    Grade,
    K,
    Pattern,
    Result,
    acceptable,
    feature,
    grade,
    nearest,
    reduced_limit,
    upgrade,
)
from follow import ProbeDelay
from test_timing import example


def pair():
    a, _, _ = example()
    b = replace(
        a, key=a.key.replace("BTC", "ETH"), symbol="ETH", partial=112, target=120
    )
    o = Grade(
        a,
        "plain",
        tuple(map(str, range(K))),
        a.end - LAG,
        8,
        0.02,
        0.01,
        -0.08,
        -0.09,
        0.005,
    )
    n = replace(o, plan=b, filled=10, net=0.07, stress=0.06, robust=0.03)
    return a, b, o, n


def trial(touch=None, cap=False, bad=False):
    a, b, o, n = pair()
    _, _, w = example()
    w = np.vstack([w, w.copy()])
    w[15:, 0] += 900
    w[:, 5] = 20000
    delay = ProbeDelay([], None)
    delay.windows = {a.key: w.copy(), b.key: w.copy()}
    if touch:
        delay.windows[touch.key][15, 2] = 105
    if bad:
        n = replace(n, debit=-0.095, bad=-0.105)
    spec = dict(ctVal="0.01", lotSz="0.01", minSz="0.01")
    return choose(
        a.end,
        [a, b],
        [],
        500,
        {"BTC": spec, "ETH": spec},
        "bounded",
        {a.key: 50.0, b.key: 50.0},
        input_order=True,
        side_limits={(a.end, "crypto", 1): 1},
        delay=delay,
        dual=True,
        shock=True,
        forecasts={a: o, b: n},
        projected_cap=cap,
    )


class History(unittest.TestCase):
    def test_wrong_reach(self):
        p, _, w = example()
        with self.assertRaises(ValueError):
            feature(p, "trend", "first", w, owner="manual")
        w[6, 0] += 60
        with self.assertRaises(ValueError):
            feature(p, "trend", "first", w, owner="system")

    def test_sparse(self):
        p, _, w = example()
        w[8, 5] = 0
        self.assertIsNone(feature(p, "trend", "first", w, owner="system"))
        self.assertIsNone(
            acceptable(p, "trend", "adaptive", {"plain": {}, "early": {}})
        )

    def test_min_history(self):
        a, *_ = pair()
        self.assertIsNone(grade(a, "plain", [], {}))

    def test_not_yet_mature(self):
        a, *_ = pair()

        def case(name, t, x):
            return Pattern(replace(a, end=t, key=name), "trend", "first", (x,))

        v = case("current", a.end, 0)
        cutoff = a.end - LAG
        rows = [
            case("a", cutoff - 1, 0.7),
            case("c", cutoff + 1, 0),
            case("z", cutoff, 0.4),
            case("b", cutoff, 0.4),
        ]
        self.assertEqual([r.plan.key for r in nearest(v, rows)], ["b", "a"])

    def test_expiry_in_denominator(self):
        a, *_ = pair()

        def earlier(i):
            return Pattern(
                replace(a, key=str(i), end=a.end - LAG - i * 900),
                "trend",
                "first",
                (0.0,),
            )

        cohort = [earlier(i) for i in range(K)]
        history = {
            str(i): Result(
                a.end - 10, int(i == 1), 1.0 if i == 1 else 0.0, 0.9 if i == 1 else 0.0
            )
            for i in range(K)
        }
        g = grade(a, "plain", cohort, {"plain": history})
        self.assertEqual((g.filled, g.net, g.robust), (1, 1 / 32, 0.0))
        history["1"] = replace(history["1"], observed=a.end)
        with self.assertRaises(ValueError):
            grade(a, "plain", cohort, {"plain": history})

    def test_better_path_checks_debit(self):
        a, b, o, n = pair()
        x = replace(n, plan=a, mode="early")

        def pick(r):
            return acceptable(
                a, "trend", "adaptive", {"plain": {a.key: o}, "early": {a.key: r}}
            )

        self.assertEqual(pick(x), "early")
        self.assertEqual(pick(replace(x, bad=-0.15)), "plain")

    def test_bind_forecast(self):
        a, b, o, n = pair()
        for invalid in [
            replace(n, plan=a),
            replace(n, latest=a.end - LAG + 60),
            replace(n, filled=o.filled),
            replace(n, stress=float("nan")),
            replace(n, members=n.members[:-1]),
            replace(n, robust=0.0),
        ]:
            self.assertFalse(
                upgrade(
                    {a: o, b: invalid},
                    Request(b, 0.8, 10),
                    SimpleNamespace(request=Request(a, 1.0, 12), risk=1.0),
                )
            )

    def test_shrink_must_still_improve(self):
        a, b, o, n = pair()
        old = SimpleNamespace(request=Request(a, 1.0, 12), risk=1.0)
        m = {a: o, b: n}
        self.assertTrue(upgrade(m, Request(b, 0.8, 9), old))
        self.assertFalse(upgrade(m, Request(b, 0.1, 1), old))
        self.assertEqual(reduced_limit({}, b, old), 0.0)

    def test_higher_score_can_replace(self):
        held, _, swaps, c = trial()
        self.assertEqual((c["confirmed"], len(swaps), held[0].symbol), (1, 1, "ETH"))

    def test_reduced_order(self):
        self.assertEqual(trial(bad=True)[0][0].symbol, "BTC")
        self.assertEqual(trial(bad=True, cap=True)[0][0].symbol, "ETH")

    def test_ack_uncertain(self):
        held, _, swaps, c = trial(pair()[0])
        self.assertEqual((c["uncertain"], len(swaps), held[0].symbol), (1, 0, "BTC"))

    def test_missed_during_cancel(self):
        held, _, swaps, c = trial(pair()[1])
        self.assertEqual((c["missed"], len(swaps), len(held)), (1, 0, 0))

    def test_opaque_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            choose(0, [], [], 500, {}, "fifo", forecasts={})
        with self.assertRaises(ValueError):
            choose(0, [], [], 500, {}, "fifo", projected_cap=True)
