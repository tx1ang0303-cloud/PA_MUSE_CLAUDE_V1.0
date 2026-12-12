import unittest
from dataclasses import replace

from minute import walk
from retention import viable
from stage_exit import Stages, debit_rate
from swing_guard import Pullback
from test_allocation import T, request
from test_minute import SPEC
from test_payoff import plan
from test_stage import FIRST, simulate


def observation(s, t, stress, peak=0.0, ready=False, first=None, paid=0.0):
    return s.observe(
        t,
        101,
        stress,
        0.5 if first else 1.0,
        first,
        98,
        100,
        0.0,
        0.07,
        paid,
        None,
        peak,
        seasoned=ready,
    )


def guard(method):
    return Stages(1, 100, 2.0, 100, 0.01, 0.0007, method)


def feed(p, t, h, l, op, c, zero=(), cut=()):
    d = p.side
    conv = lambda x: 100 + d * x
    out = []
    for i in range(15):
        if i in cut:
            continue
        high, low = sorted([conv(h), conv(l)], reverse=True)
        v = p.push(t + 60 * i, conv(op), high, low, conv(c), 0.0 if i in zero else 1.0)
        if v is not None:
            out.append((t + i * 60 + 60, v))
    return out


class Swings(unittest.TestCase):
    def test_two_legs_both_sides(self):
        for side in (1, -1):
            p = Pullback(side, 0.01, T - 60)
            self.assertFalse(feed(p, T, 3, 1, 1.5, 2))
            self.assertFalse(feed(p, T + 900, 2.8, 0.85, 2, 1))
            self.assertFalse(feed(p, T + 1800, 3.5, 0.8, 1, 2.9))
            self.assertEqual(
                feed(p, T + 2700, 3.9, 2.0, 2.1, 3.1), [(T + 3600, 100 + 0.79 * side)]
            )

    def test_entry_bar_excluded(self):
        p = Pullback(1, 0.01, T)
        self.assertFalse(feed(p, T, 3, 1, 1.5, 2))
        self.assertFalse(feed(p, T + 900, 2.8, 0.85, 2, 1))
        self.assertFalse(feed(p, T + 1800, 4, 1, 2, 3.9))

    def test_crossing_does_not_confirm_itself(self):
        p = Pullback(1, 0.01, T - 60)
        feed(p, T, 3, 1, 1.5, 2)
        self.assertFalse(feed(p, T + 900, 4, 0.8, 2, 3.9))
        self.assertFalse(feed(p, T + 1800, 4.3, 1, 2, 4.0))
        self.assertFalse(feed(p, T + 2700, 5, 2, 4.9, 4.8))
        self.assertEqual(feed(p, T + 3600, 5.2, 2.5, 3, 5.1), [(T + 4500, 100.79)])

    def test_bad_period_resets_pattern(self):
        for kw in (
            dict(zero=[0]),
            dict(zero=[14]),
            dict(zero=[1, 2, 3, 4]),
            dict(cut=[3]),
        ):
            p = Pullback(1, 0.01, T - 60)
            feed(p, T, 3, 1, 1.5, 2)
            feed(p, T + 900, 2.8, 0.85, 2, 1, **kw)
            self.assertFalse(feed(p, T + 1800, 4, 1, 2, 3.9))

    def test_cannot_outsource_bar_to_bad_tick(self):
        for bad in (float("nan"), -1, 0):
            with self.assertRaises(ValueError):
                Pullback(1, bad, T)
        p = Pullback(1, 0.01, T - 60)
        p.push(T, 99, 102, 98, 101, 1)
        for t in [T, T - 60, T + 1]:
            with self.assertRaises(ValueError):
                p.push(t, 99, 102, 98, 101, 1)
        with self.assertRaises(ValueError):
            p.push(T + 60, 99, 102, 98, 103, 1)

    def test_structure_guard(self):
        s = guard("pivot")
        self.assertEqual(s.on_pullback(99.8, 99, 99.95, 100, 0), 99.0)
        self.assertEqual(s.on_pullback(99.8, 99, 100.6, 100, 0), 99.8)
        self.assertLess(s.floor, 0)
        self.assertEqual(s.on_pullback(99.5, 99.8, 100.6, 100, 0), 99.8)
        self.assertEqual(s.on_pullback(101, 99.8, 101, 100, 0), 99.8)
        self.assertEqual(s.on_pullback(101, 99.8, 102, 100, 0.1), 101.0)
        v = s.floor
        self.assertGreater(v, 0)
        self.assertGreaterEqual(observation(s, T + 900, 0.1, paid=0.2), 101.0)
        self.assertEqual(s.floor, v)

    def test_initial_stop_is_hard_limit(self):
        s = guard("pivot")
        self.assertEqual(s.on_pullback(96.0, 95, 102, 100, 0.1), 95.0)
        self.assertIsNone(s.floor)


class Recovery(unittest.TestCase):
    def test_isolate_manual_and_bad_terms(self):
        for mode in ["green", "pivot", "half", "principal", "recover", "reserve"]:
            kw = dict(
                order="capped",
                hours=72,
                funding_guard=True,
                premise=100,
                stage_rule=mode,
            )
            for x in [
                dict(owner="manual"),
                dict(owner="external"),
                dict(hours=24),
                dict(funding_guard=False),
                dict(premise=None),
            ]:
                with self.assertRaises(ValueError):
                    walk(
                        plan(),
                        102,
                        0.01,
                        [],
                        {},
                        "swing",
                        **(dict(kw, owner="system") | x),
                    )
            with self.assertRaises(ValueError):
                walk(plan(), 101, 0.01, [], {}, "swing", owner="system", **kw)

    def test_1r_not_wick(self):
        for d in (1, -1):
            x = 100 + d * 1.7
            p = simulate(
                FIRST + [(x, x + 0.1, x - 0.1, x, 1), (x, 102, 98, 99, 1)],
                "principal",
                d,
            )
            self.assertEqual(p["floor_r"], 0.0)
            self.assertGreater(p["stress_r"], 0)
            self.assertEqual(p["protected"], T + 120)
            a = simulate(FIRST + [(100, 101.9, 98.1, 100, 1)], "principal", d)
            self.assertIsNone(a["floor_r"])

    def test_adverse_clock(self):
        s = guard("recover")
        observation(s, T, -1.5)
        observation(s, T + 60, -1.2, ready=True)
        observation(s, T + 900, -0.99, ready=True)
        observation(s, T + 960, 0.3, ready=True)
        self.assertEqual(s.adverse_at, 0)
        self.assertIsNone(s.floor)
        observation(s, T + 1800, -1.0, ready=True)
        self.assertIsNone(s.floor)
        observation(s, T + 1860, 0.06, ready=True)
        self.assertIsNone(s.floor)
        px = observation(s, T + 1920, 0.2, ready=True)
        self.assertEqual((s.floor, s.adverse_at), (0.0, T + 1800))
        self.assertGreater(px, 100.32)
        self.assertGreaterEqual(
            observation(s, T + 2700, -0.65, ready=True, paid=0.07), px
        )

    def test_recovery_uses_market_horizon(self):
        for m, n in [("stock", 45), ("crypto", 255)]:
            p = replace(
                request(market=m).plan, exit_by=T + 24 * 3600 if m == "stock" else None
            )
            bars = (
                FIRST
                + [(99.5, 99.6, 99.3, 99.5, 1)] * (n - 1)
                + [(100.6, 100.7, 100.5, 100.6, 1), (100.6, 100.6, 98, 99, 1)]
            )
            z = walk(
                p,
                102,
                0.01,
                [(T + 60 * i, *bar) for i, bar in enumerate(bars)],
                {},
                "swing",
                owner="system",
                order="capped",
                hours=72,
                funding_guard=True,
                premise=100.0,
                stage_rule="recover",
            )
            self.assertEqual(z["adverse_at"], T + n * 60)
            self.assertEqual(z["protected"], T + (n + 1) * 60)
            self.assertGreater(z["stress_r"], 0.0)

    def test_gap_is_not_repaired(self):
        p = simulate(
            FIRST + [(100.6, 100.7, 100.5, 100.6, 1), (99, 100, 98, 99, 1)], "green"
        )
        self.assertEqual(p["reason"], "gap_stop")
        self.assertLess(p["stress_r"], p["floor_r"])

    def test_receipt_does_not_qualify(self):
        s = guard("green")
        observation(s, T, 0.10, paid=-0.09)
        self.assertIsNone(s.floor)
        observation(s, T + 60, 0.10)
        self.assertEqual(s.floor, 0.0)

    def test_half_trigger(self):
        s = guard("half")
        observation(s, T, 0.99)
        self.assertIsNone(s.floor)
        observation(s, T + 60, 1.0)
        self.assertEqual(s.floor, 0.0)

    def test_unaffordable(self):
        p = plan()
        self.assertTrue(viable(p, dict(volume_cap=500.0), {p.symbol: SPEC}))
        self.assertFalse(viable(p, dict(volume_cap=1.0), {p.symbol: SPEC}))


class SettlementRisk(unittest.TestCase):
    def test_history_clock(self):
        rates = {
            T + 3600: 0.4,
            T - 8 * 3600: 0.3,
            T - 7 * 3600: 0.02,
            T - 3600: -0.03,
            T: 0.001,
        }
        self.assertEqual(debit_rate(rates, T + 2640, 1), 0.0)
        self.assertEqual(debit_rate(rates, T + 2700, 1), 0.02)
        self.assertEqual(debit_rate(rates, T + 3540, -1), 0.03)
        self.assertEqual(debit_rate(rates, T + 3600, 1), 0.0)
        self.assertEqual(debit_rate({T: 0.02}, T + 2700, -1), 0.0)
        self.assertEqual(debit_rate({}, T + 2700, -1), 0.0)

    def test_invalid(self):
        for d, t in [(0, T), (True, T), (1, T + 1)]:
            with self.assertRaises(ValueError):
                debit_rate({}, t, d)
        with self.assertRaises(ValueError):
            debit_rate({T: float("nan")}, T + 2700, 1)

    def test_receipts_are_not_debits(self):
        data = FIRST + [(101, 101.2, 100.9, 101.1, 1)] * 44 + [(101, 101.1, 98, 99, 1)]
        for d in (1, -1):
            bars = (
                data
                if d == 1
                else [(200 - o, 200 - l, 200 - h, 200 - c, v) for o, h, l, c, v in data]
            )
            trace = []
            base = simulate(bars, "recover", d, fees={T: 0.002 * d})
            stricter = simulate(bars, "reserve", d, trace, fees={T: 0.002 * d})
            future = simulate(
                bars, "reserve", d, fees={T: 0.002 * d, T + 3600: -0.15 * d}
            )
            credit = simulate(bars, "reserve", d, fees={T: -0.002 * d})
            self.assertEqual(stricter, future)
            self.assertGreater(stricter["net_r"], base["net_r"])
            self.assertEqual(credit["stop"], base["stop"])
            self.assertEqual(trace[-1][0], T + 2700)
            self.assertGreater(d * (trace[-1][3] - trace[-2][3]), 0.18)

    def test_no_floor_no_change(self):
        data = FIRST * 45 + [(100, 100, 98, 99, 1)]
        x = simulate(data, "reserve", fees={T: 0.05})
        self.assertIsNone(x["floor_r"])
        self.assertEqual(x["stop"], x["initial_stop"])
