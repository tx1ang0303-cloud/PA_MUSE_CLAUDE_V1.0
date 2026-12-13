"""Boundaries specific to the PA63 replay."""

import unittest
from math import inf, nan
from types import SimpleNamespace

from quota_stream import CASES, Balance, mixed
from room_forecast import cutoff
from rotate_check import enlarge, exclusions, friction, tick_cost
from rotate_limit import ask
from rotate_stream import (
    MODES,
    Candidate,
    Miss,
    candidate,
    decide,
    latest_miss,
    manifest,
)

T = 1741619700
X = Candidate(13, 0.5, True)
M = Miss(T - 900, "a", 0.25)


def choose(arm="upgrade", x=X, t=T, m=M, **kw):
    return decide(
        arm, x, t, m, **dict({"busy": False, "profitable": True, "cross": False}, **kw)
    )


def batch(key="a", **kw):
    return dict(
        {"stamp": T, "key": key, "pair_risk": 1.0, "each": 0.99, "slots": 1, "qty": 0},
        **kw,
    )


class Rotate(unittest.TestCase):
    def test_request(self):
        plan = SimpleNamespace(symbol="A", entry=3.0, end=1)
        p = {"a": plan}
        meta = {"A": {"ctVal": "0.1"}}
        b = {"a": (1, 0.09009, 0.3)}
        self.assertEqual(ask(b, 5, p, meta)["a"], (1, 0.45045, 1.5))
        self.assertEqual(ask(b, 1, p, meta), b)

    def test_clock_must_match(self):
        p = {"a": SimpleNamespace(symbol="A", entry=3.0, end=1)}
        with self.assertRaises(ValueError):
            ask({"a": (2, 0.09009, 0.3)}, 2, p, {"A": {"ctVal": "0.1"}})

    def test_invalid_sizing(self):
        for m in (True, 0, 3.7, -1, 3):
            with self.assertRaises(ValueError):
                ask({}, m, {}, {})

    def test_no_new_bids(self):
        self.assertEqual(ask({}, 10, {}, {}), {})

    def test_protocol(self):
        manifest()

    def test_reference(self):
        self.assertEqual(choose("base"), "primary_only")

    def test_occupied(self):
        for arm in MODES:
            self.assertEqual(choose(arm, busy=True), "occupied")

    def test_mixed_books(self):
        b = {k: Balance() for k in CASES}
        b[7, 0].settle(T, 0.1)
        for arm in MODES:
            self.assertEqual(choose(arm, cross=mixed(b)), "mixed")

    def test_unearned(self):
        self.assertEqual(choose("merge", profitable=False, m=None), "eligible")
        for arm in MODES[2:]:
            self.assertEqual(choose(arm, profitable=False), "no_surplus")

    def test_no_comparator(self):
        self.assertEqual(choose("earned", m=None), "eligible")
        for arm in MODES[3:]:
            self.assertEqual(choose(arm, m=None), "no_miss")

    def test_unconfirmed(self):
        x = Candidate(24, 0.7, False)
        self.assertEqual(choose("after", x), "eligible")
        for arm in ("vote", "upgrade"):
            self.assertEqual(choose(arm, x), "unconfirmed")

    def test_equality(self):
        self.assertEqual(choose(x=Candidate(23, M.value, True)), "not_better")

    def test_weaker(self):
        x = Candidate(23, 0.1, True)
        self.assertEqual(choose("vote", x), "eligible")
        self.assertEqual(choose(x=x), "not_better")

    def test_upgrade(self):
        self.assertEqual(choose(), "eligible")

    def test_old_vintage(self):
        self.assertEqual(choose(m=Miss(cutoff(T) - 1, "z", 0.01)), "no_miss")

    def test_current_or_future(self):
        for t in [T, T + 1]:
            with self.assertRaises(ValueError):
                choose(m=Miss(t, "z", 0.2))

    def test_clock(self):
        for t in (0, float(T), -1):
            with self.assertRaises(ValueError):
                choose(t=t)

    def test_rank(self):
        for r in (True, 0, 1, 12, 25, 13.5):
            with self.assertRaises(ValueError):
                choose(x=Candidate(r, 0.5, True))

    def test_values(self):
        for v in [inf, nan, -1.0, 0.0]:
            with self.assertRaises(ValueError):
                Candidate(15, v, True)
            with self.assertRaises(ValueError):
                Miss(T, "a", v)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            choose("anything")

    def test_bad_status(self):
        with self.assertRaises(ValueError):
            choose(busy="0")

    def test_gate(self):
        raw = {
            "rank": 13,
            "pattern": 1,
            "prior": 1,
            "legacy": 1,
            "standard": 1,
            "stamp": T,
            "cutoff": cutoff(T),
            "key": "k",
            "market": "crypto",
            "symbol": "ZZ",
            "n": 15,
            "both": 1,
        }
        p = SimpleNamespace(end=T, key="k", symbol="ZZ", market="crypto")
        for name, bad in {
            "rank": 25,
            "pattern": 0,
            "prior": 0,
            "legacy": 0,
            "standard": 0,
            "stamp": T - 1,
            "cutoff": 0,
            "key": "",
            "market": "stock",
            "symbol": "YY",
            "n": 14,
            "both": 2,
        }.items():
            with self.assertRaises(ValueError):
                candidate(p, dict(raw, **{name: bad}))

    def test_placed_annuls_miss(self):
        self.assertIsNone(latest_miss(T, [batch(), batch("b", qty=1)], {}))

    def test_equal_room(self):
        self.assertIsNone(latest_miss(T, [batch(each=1)], {}))

    def test_full_slots(self):
        self.assertIsNone(latest_miss(T, [batch(slots=0)], {}))

    def test_tie(self):
        r = {"a": Candidate(9, 0.5, True), "b": Candidate(2, 0.5, False)}
        self.assertEqual(latest_miss(T, [batch(), batch("b")], r).key, "b")

    def test_value_precedes_rank(self):
        r = {"a": Candidate(9, 0.5, False), "b": Candidate(2, 0.49, True)}
        self.assertEqual(latest_miss(T, [batch("b"), batch()], r).key, "a")

    def test_mismatched_times(self):
        with self.assertRaises(ValueError):
            latest_miss(T, [batch(stamp=T - 1)], {})

    def test_bad_tick(self):
        for x in ("0", "-3", "Infinity", "NaN"):
            with self.assertRaises(ValueError):
                tick_cost({"qty": "2"}, {"ctVal": "1", "tickSz": x})

    def test_face_tick(self):
        self.assertAlmostEqual(
            tick_cost({"qty": "2.4"}, {"ctVal": "0.1", "tickSz": "0.01"}), 0.0024
        )

    def test_cost(self):
        tape = SimpleNamespace(meta={"zz": {"ctVal": "1", "tickSz": ".001"}})
        r = friction({"symbol": "zz", "qty": ".2", "net": ".0001"}, tape)
        self.assertLess(r["net1"], 0.0)
        self.assertAlmostEqual(r["buffer"], 0.5)
        self.assertAlmostEqual(r["net2"], -0.0003)

    def test_scale(self):
        for m in (0, -1, 0.5, True):
            with self.assertRaises(ValueError):
                enlarge({}, [], None, m)

    def test_omit_symbol_covers_unfilled(self):
        db = SimpleNamespace(
            plans={
                k: SimpleNamespace(key=k, symbol=s)
                for k, s in zip("abcd", "xxxy", strict=True)
            }
        )
        cases = {
            (k, l): s
            for k, l, s in exclusions(
                db, {"a": {"net": 0}, "b": {"net": 0.2}, "d": {"net": 0.1}}
            )
        }
        self.assertEqual(cases["symbol", "x"], set("abc"))
        self.assertEqual(cases["pair", "top2"], set("bd"))


if __name__ == "__main__":
    unittest.main()
