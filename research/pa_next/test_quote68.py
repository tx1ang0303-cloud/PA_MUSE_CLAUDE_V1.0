"""PA68. Price bounds, activation order and exact whole-contract requests."""

from dataclasses import dataclass, replace
from decimal import Decimal as D
from types import SimpleNamespace as NS
from unittest import TestCase, main

from minute import SplitPlan, walk
from quote68_addon import ceiling
from quote68_check import verify_tick
from quote68_lock import near
from quote68_price import POLICIES, limit, manifest, observe
from quote68_size import lot
from quote68_study import pair


@dataclass(frozen=True)
class Example:
    entry: float = 100.0
    partial: float = 101.0
    stop: float = 98.0
    target: float = 105.0
    side: int = 1
    gate: bool = True
    end: int = 900
    expiry: int = 1800


class Cases(TestCase):
    def setUp(self):
        self.p = Example()
        self.spec = {"ctVal": "0.01", "minSz": "1", "lotSz": "1"}
        self.rows = [(t, 100, 100.8, 99.5, 100.75, 1.0) for t in range(900, 1800, 60)]

    def test_manifest(self):
        manifest()

    def calc(self, policy="half", **kw):
        return limit(replace(self.p, **kw), 0.01, policy, owner="system")

    def fill(self, q=99.5, mode="paid_guard", owner="system"):
        return observe(self.p, 0.01, q, mode, self.rows, owner=owner)

    def test_long(self):
        self.assertLess(self.calc(), 99.5)

    def test_short(self):
        self.assertGreater(self.calc(stop=102, partial=99, target=97, side=-1), 100.5)

    def test_gate_ineligible(self):
        self.assertIsNone(self.calc("gate"))

    def test_gate_keep(self):
        self.assertEqual(self.calc("gate", partial=104), 100)

    def test_no_chase(self):
        self.assertEqual(self.calc(partial=104), 100)

    def test_skipped(self):
        self.assertIsNone(self.calc("toll", stop=99.93))

    def test_gap(self):
        self.assertLess(self.calc("gap"), self.calc())

    def test_infeasible(self):
        self.assertIsNone(self.calc("gap", stop=99.5))

    def test_joint(self):
        self.assertEqual(self.calc("both"), min(self.calc(), self.calc("toll")))

    def test_manual(self):
        self.assertRaises(ValueError, limit, self.p, 0.01, "half", owner="manual")

    def test_bad_tick(self):
        self.assertRaises(ValueError, limit, self.p, False, "half", owner="system")

    def test_bad_entry(self):
        self.assertRaises(ValueError, self.calc, entry=100.003)

    def test_ungated(self):
        self.assertRaises(ValueError, self.calc, gate=False)

    def test_invalid_side(self):
        self.assertRaises(ValueError, self.calc, side=True)

    def test_bad_method(self):
        self.assertRaises(ValueError, self.calc, "free")

    def test_exhaustive(self):
        for d in (-1, 1):
            for i in (1, 7, 41, 93, 158, 430):
                for j in (10, 55, 96, 200, 340):
                    p = replace(
                        self.p,
                        side=d,
                        stop=round(100 - i * d / 100, 2),
                        partial=round(100 + j * d / 100, 2),
                        target=100 + 5 * d,
                    )
                    for policy in POLICIES:
                        verify_tick(
                            p, 0.01, limit(p, 0.01, policy, owner="system"), policy
                        )

    def test_too_cheap(self):
        self.assertRaises(ValueError, verify_tick, self.p, 0.01, D("98.25"), "half")

    def test_too_expensive(self):
        self.assertRaises(ValueError, verify_tick, self.p, 0.01, D("99.50"), "half")

    def test_no_retroactive_fill(self):
        self.rows[0] = (900, 100, 100.8, 99.1, 100.75, 1)
        self.assertEqual(self.fill().hit, 0)

    def test_touch(self):
        self.assertEqual(self.fill().code, "expired")

    def test_trade_through(self):
        self.assertEqual(self.fill(99.51).hit, 960)

    def test_delay(self):
        self.assertEqual(self.fill(99.51, "lag_guard").hit, 1020)

    def test_entry_clock(self):
        self.rows[1] = (960, 100, 100.9, 98.9, 100.6, 1.0)
        self.rows[2] = None
        self.assertEqual(self.fill().hit, 960)

    def test_wait_for_proof(self):
        self.rows = [(t, 100, 100.2, 99.3, 100.1, 1) for t in range(900, 1800, 60)]
        self.assertEqual(self.fill().code, "unconfirmed")

    def test_trigger_break(self):
        self.rows[0] = (900, 100, 100.8, 97.0, 100.7, 1.0)
        self.assertEqual(self.fill().code, "broken")

    def test_after_stop(self):
        self.rows[1] = (960, 100, 100.8, 97.0, 100.7, 1.0)
        self.assertEqual(self.fill().hit, 960)

    def test_spent(self):
        self.rows[1] = (960, 101, 101.2, 99, 100, 1.0)
        self.assertEqual(self.fill().code, "spent")

    def test_void_bar(self):
        self.rows[1] = (960, 100, 100.8, 98.6, 100.7, 0.0)
        self.assertFalse(self.fill().hit)

    def test_gapped_history(self):
        del self.rows[1]
        self.assertRaises(ValueError, self.fill)

    def test_manual_wait(self):
        self.assertRaises(ValueError, self.fill, owner="manual")

    def test_adverse(self):
        self.assertRaises(ValueError, self.fill, 100.01)

    def test_beyond(self):
        self.assertRaises(ValueError, self.fill, 98)

    def test_partial_tick(self):
        self.assertRaises(ValueError, self.fill, 99.551)

    def test_hundred(self):
        self.assertEqual(lot(self.p, self.spec, 100), (True, 100.0, 100.1))

    def test_double(self):
        self.assertEqual(lot(self.p, self.spec, 200), (True, 200.0, 200.2))

    def test_min_per_side(self):
        self.assertFalse(lot(self.p, dict(self.spec, minSz="51"), 100)[0])

    def test_step_per_side(self):
        self.assertFalse(lot(self.p, dict(self.spec, lotSz="4"), 100)[0])

    def test_wrong_units(self):
        self.assertRaises(ValueError, lot, self.p, dict(self.spec, ctVal="0"), 100)

    def test_invalid_quantity(self):
        self.assertRaises(ValueError, lot, self.p, self.spec, 100.0)

    def test_reference(self):
        u = NS(tx={}, bids={}, v={"net": 0.0})
        v = NS(tx={"a": {"net": -1.0}}, bids={"a": (60, 2, 1)}, v={"net": -1.0})
        self.assertEqual(pair(u, v, True)["saved"], 1.0)
        self.assertRaises(ValueError, pair, v, u, True)


class StopTrial(TestCase):
    def example(self, op=101.1, d=1, owner="system"):
        label = "H1" if d == 1 else "L1"
        p = SplitPlan(
            f"pa1/crypto/BTC/18000/{label}/{d}",
            "BTC",
            "crypto",
            label,
            d,
            18000,
            18900,
            100.0,
            100.0 - d * 2,
            100.0 + d * 8,
            None,
            18000,
            15300,
            16200,
            18000,
            100.0 + d * 4,
            True,
        )
        z = [
            (18000, 100, 101.5, 99.0, 101.0, 10),
            (18060, 100.0, 101.3, 99.9, 101.0, 10),
            (18120, op, 102, 99, 101.0, 10),
        ]
        if d < 0:
            z = [(t, 200 - o, 200 - l, 200 - h, 200 - c, v) for t, o, h, l, c, v in z]
        return walk(
            p,
            p.partial,
            0.01,
            z,
            {},
            "swing",
            owner=owner,
            order="capped",
            hours=72,
            funding_guard=True,
            premise=100.0 - d,
            stage_rule="reserve",
            overlay="staged",
            not_before=18060,
            entry_test="proof66_post",
            wait_minutes=15,
            take_bounce=True,
            trial="quote68_tick",
        )

    def test_guard(self):
        e = self.example()
        self.assertEqual(
            (e["entry_time"], e["tighter"][0][0], e["exit_end"]), (18060, 18120, 18180)
        )
        self.assertEqual(e["final_px"], 100.99)

    def test_short_guard(self):
        self.assertEqual(self.example(d=-1)["final_px"], 99.01)

    def test_gap(self):
        e = self.example(99.9)
        self.assertEqual(e["reason"], "gap_stop")
        self.assertEqual(e["final_px"], 99.9)
        self.assertLess(e["net_r"], 0)

    def test_short_gap(self):
        self.assertEqual(self.example(99.9, -1)["final_px"], 100.1)

    def test_refuse_manual(self):
        self.assertRaises(ValueError, self.example, owner="manual")

    def test_no_profit(self):
        self.assertIsNone(near(100.1, 100, 0.01, 1, 0, 0))

    def test_no_credit(self):
        self.assertIsNone(near(100.1, 100, 0.01, 1, -1, 0))

    def test_pad(self):
        self.assertIsNone(near(101, 100, 0.01, 1, 0.3, 0.3))

    def test_carry(self):
        self.assertIsNone(near(99, 100, 0.01, -1, 0.6, 0))

    def test_off_grid(self):
        self.assertEqual(near(101.009, 100, 0.01, 1, 0, 0), 100.99)

    def test_neg_pad(self):
        self.assertRaises(ValueError, near, 101, 100, 0.01, 1, 0, -1)

    def test_bad_tick(self):
        self.assertRaises(ValueError, near, 101, 100, 0, 1, 0, 0)

    def test_bad_direction(self):
        self.assertRaises(ValueError, near, 101, 100, 0.01, True, 0, 0)

    def test_smaller_allowed(self):
        db = NS(plans={"a": Example()})
        b = NS(tape=NS(meta={"BTC": {"ctVal": "0.01", "minSz": "1", "lotSz": "1"}}))
        db.plans["a"] = NS(symbol="BTC", entry=100)
        x = {"a": (60, 20.02, 20)}
        self.assertEqual(ceiling(db, b, x, 100), x)
        self.assertEqual(
            ceiling(db, b, {"a": (60, 260.26, 260)}, 200), {"a": (60, 200.2, 200)}
        )


if __name__ == "__main__":
    main()
