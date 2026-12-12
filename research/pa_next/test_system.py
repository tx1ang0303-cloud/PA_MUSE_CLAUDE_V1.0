"""Executable acceptance tests. Use Python 3.11+ and unittest."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict, replace

from observer import change, database, hourly, inspect_packet, token
from replay import simulate
from safety import Intent, Manual, capacity, handoff, manual, receipt
from structure import STEP, Bar, Pivot, attempt, evaluate, reversal, swings
from validation import overlaps, room_at_signal, screening


def fixture():
    bars = [Bar(i * STEP, 100, 101, 99, 100, True) for i in range(1, 49)]
    bars[-10] = replace(bars[-10], high=105)
    bars[-8] = replace(bars[-8], low=95)
    bars[-1] = Bar(48 * STEP, 95.1, 96, 94.8, 95.9, True)
    return bars


def decide(bars):
    return evaluate("ETH", "crypto", bars, 0.01, bars[-1].end)


def packet():
    return {
        "symbol": "ETH",
        "market": "crypto",
        "bars": [asdict(b) for b in fixture()],
        "tick": 0.01,
        "now": 48 * STEP,
    }


class Reading(unittest.TestCase):
    def test_attempt_needs_another_pullback(self):
        highs = [10, 9, 8, 9, 10, 10, 9]
        bars = [
            Bar((i + 1) * STEP, x - 1, x, x - 2, x, True) for i, x in enumerate(highs)
        ]
        self.assertEqual(
            [attempt(bars[:i], 1) for i in range(1, 8)], [0, 1, 1, 0, 0, 0, 2]
        )
        mirror = [replace(b, low=20 - b.high) for b in bars]
        self.assertEqual(attempt(mirror, -1), 2)

    def test_confirmation_clock(self):
        bars = fixture()
        self.assertFalse(swings(bars[:-8]))
        p = swings(bars[:-7])[0]
        self.assertEqual((p.price, p.known), (105, p.end + 2 * STEP))

    def test_range(self):
        p, reason = decide(fixture())
        self.assertEqual(reason, "watch_trigger")
        self.assertEqual((p.entry, p.stop, p.target), (96.01, 94.79, 100))
        self.assertEqual((p.expiry, p.decision_time), (49 * STEP, 48 * STEP))
        bars = [
            Bar(b.end, 200 - b.open, 200 - b.low, 200 - b.high, 200 - b.close, True)
            for b in fixture()
        ]
        q, _ = decide(bars)
        self.assertEqual((q.entry, q.stop, q.side), (103.99, 105.21, -1))

    def test_conflict(self):
        bars = fixture()
        bars[-1] = replace(bars[-1], high=106)
        self.assertEqual(decide(bars)[1], "outside_conflict")

    def test_tight(self):
        self.assertEqual(
            decide([Bar(i * 900, 99, 101, 99, 100, True) for i in range(1, 49)])[1],
            "tight_range",
        )

    def test_faults(self):
        for patch in (
            {"confirmed": False},
            {"high": 91},
            {"low": float("nan")},
            {"open": 0},
        ):
            bars = fixture()
            bars[2] = replace(bars[2], **patch)
            self.assertEqual(decide(bars)[1], "invalid_history")
        bars = fixture()
        bars[2] = bars[1]
        self.assertEqual(decide(bars)[1], "discontinuous")
        for now in (48 * STEP - 1, 49 * STEP):
            self.assertEqual(
                evaluate("BTC", "crypto", fixture(), 0.1, now)[1], "stale_or_future"
            )

    def test_cash(self):
        bars = fixture()
        self.assertEqual(
            evaluate("QQQ", "stock", bars, 0.01, bars[-1].end)[1], "unknown_session"
        )
        end = bars[-1].end
        self.assertEqual(
            evaluate(
                "QQQ",
                "stock",
                bars,
                0.01,
                end,
                session=(end - 12 * STEP, end + 2 * STEP),
            )[1],
            "outside_session",
        )

    def test_reversal_needs_ordered_legs(self):
        points = [
            Pivot(-1, 80, 900, 2700),
            Pivot(1, 100, 3600, 5400),
            Pivot(-1, 90, 6300, 8100),
            Pivot(1, 110, 9000, 10800),
        ]
        bars = [
            Bar(11700, 94, 95, 87, 88, True),
            Bar(12600, 90, 105, 90, 104, True),
            Bar(13500, 100, 100, 85, 86, True),
        ]
        for n, name in enumerate(("mtr_break", "mtr_retest", "mtr_second_push"), 1):
            self.assertEqual(reversal(bars[:n], points), name)
        self.assertIsNone(reversal([replace(bars[0], end=9900)], points))

    def test_expiry(self):
        p, _ = decide(fixture())
        for b in (
            Bar(p.expiry, 95, 96, 94, 95, True),
            Bar(p.expiry + STEP, 95, 97, 94, 95, True),
        ):
            self.assertIsNone(simulate(p, [b], 0, {}))

    def test_stop_first(self):
        p, _ = decide(fixture())
        b = Bar(p.expiry, 95, 110, 94, 100, True)
        r = simulate(p, [b], 0, {})
        self.assertEqual((r["reason"], r["ambiguous"], r["gross_r"]), ("stop", 1, -1))
        self.assertLess(r["stress_r"], r["net_r"])

    def test_price_gap_and_funding(self):
        p, _ = decide(fixture())
        bars = [
            Bar(p.expiry, 97, 98, 95, 96, True),
            Bar(p.expiry + STEP, 93, 94, 90, 91, True),
        ]
        r = simulate(p, bars, 0, {p.expiry: 0.001})
        self.assertEqual((r["entry"], r["exit"]), (97, 93))
        self.assertAlmostEqual(r["funding_r"], 0.093 / r["risk"])


def snap(side=1):
    return Manual(
        ("paper", "TEST", "isolated", "long" if side == 1 else "short", "A"),
        "manual",
        side,
        5,
        100 - side,
        100,
        0.1,
        100 - 3 * side,
        complete=True,
    )


class Protection(unittest.TestCase):
    def test_fixed_and_follow(self):
        for side in (-1, 1):
            s = snap(side)
            self.assertEqual(manual(s), ("model_initial", s.initial, 5))
            self.assertEqual(manual(replace(s, quote=100)), manual(s))
            guard = replace(
                s,
                quote=100 + 6 * side,
                source="guard",
                order_price=s.initial,
                order_units=5,
            )
            self.assertEqual(
                manual(guard), ("model_tighten_or_resize", 100 + 3 * side, 5)
            )
            better = replace(guard, order_price=100 + 4 * side)
            self.assertEqual(manual(better), ("hold", None, None))
            self.assertEqual(manual(replace(better, quote=100 + 3 * side))[0], "review")

    def test_ownership(self):
        for fields in (
            {"owner": "mixed"},
            {"owner": "unknown"},
            {"owner": "system"},
            {"complete": False},
            {"pending": True},
            {"tightest": 101},
            {"identity": ()},
            {"units": float("nan")},
        ):
            self.assertEqual(manual(replace(snap(), **fields)), ("review", None, None))
        user = replace(snap(), source="user", order_price=97, order_units=5)
        self.assertEqual(manual(user)[0], "hold")
        self.assertEqual(manual(replace(user, quote=105))[0], "review")

    def test_receipt(self):
        ticket = Intent("A", "BTC", 1, 10, 2)
        args = ("A", "BTC", 1, "exchange1")
        partial = receipt(ticket, *args, "partial", 4)
        self.assertAlmostEqual(partial.outstanding + partial.position_risk, 2)
        self.assertEqual(partial, receipt(partial, *args, "partial", 4))
        for status, total in (
            ("timeout", 4),
            ("partial", 3),
            ("filled", 5),
            ("partial", 11),
        ):
            with self.assertRaises(ValueError):
                receipt(partial, *args, status, total)
        terminal = receipt(partial, *args, "cancelled", 4)
        self.assertEqual((terminal.outstanding, terminal.position_risk), (0, 0.8))
        with self.assertRaises(ValueError):
            receipt(terminal, *args, "filled", 10)
        with self.assertRaises(ValueError):
            receipt(partial, "A", "BTC", 1, "another", "filled", 10)

    def test_limits(self):
        order = Intent("x", "SOXL", 1, 2, 1)
        for sym, risk, verified in (
            ("SOXS", 1, True),
            ("NVDA", 1, True),
            ("ETH", 3, True),
            ("ETH", 1, False),
        ):
            self.assertFalse(
                capacity(
                    [(sym, risk, verified)], order, 3, complete=True, blocked=False
                )
            )
        self.assertTrue(
            capacity([("BTC", 2, True)], order, 3, complete=True, blocked=False)
        )
        self.assertFalse(capacity([], order, 3, complete=True, blocked=True))
        self.assertFalse(capacity([], order, 3, complete=False, blocked=False))

    def test_handoff_requires_facts(self):
        self.assertEqual(len(handoff({})), 8)
        facts = dict.fromkeys(handoff({}), True)
        self.assertFalse(handoff(facts))
        for flag in facts:
            self.assertEqual(handoff({**facts, flag: 1}), (flag,))


class Control(unittest.TestCase):
    def test_rollback_restart(self):
        with tempfile.TemporaryDirectory() as d:
            with closing(database(d, True)) as db:
                self.assertIsNone(token(db))
                change(db, "observe")
                old = token(db)
                self.assertTrue(inspect_packet(db, old, packet())["recorded"])
                self.assertFalse(inspect_packet(db, old, packet())["recorded"])
                with closing(database(d)) as other:
                    change(other, "rollback")
                    self.assertIsNone(token(db))
                    change(other, "observe")
                    self.assertEqual(
                        inspect_packet(db, old, packet())["reason"], "observer_stopped"
                    )
            with closing(database(d)) as reopened:
                self.assertEqual(hourly(reopened)[0]["plans"], 1)
                self.assertIsNone(hourly(reopened)[0]["real_fills"])
                self.assertFalse(
                    inspect_packet(reopened, token(reopened), packet())["recorded"]
                )
            with self.assertRaises(FileExistsError):
                database(d, True)

    def test_transaction(self):
        with tempfile.TemporaryDirectory() as d, closing(database(d, True)) as db:
            change(db, "observe")
            db.execute(
                "CREATE TRIGGER fail BEFORE INSERT ON scans BEGIN SELECT RAISE(ABORT,'fail'); END"
            )
            with self.assertRaises(sqlite3.IntegrityError):
                inspect_packet(db, token(db), packet())
            self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0], 0)

    def test_cutoff(self):
        row = {
            "market": "crypto",
            "setup": "H1",
            "signal": 1,
            "exit_end": 2,
            "net_r": 1,
            "stress_r": 1,
            "gross_r": 1,
            "fee_r": 0,
            "funding_r": 0,
            "ambiguous": 0,
            "side": 1,
            "symbol": "ETH",
        }
        future = dict(row, signal=30, exit_end=31)
        first, later = screening([row] * 29 + [dict(row, exit_end=30), future], 30)
        self.assertEqual((first[0]["n"], len(later)), (29, 0))
        self.assertEqual(len(screening([row] * 30 + [future], 30)[1]), 1)
        self.assertEqual(len(list(overlaps([row, row, future]))), 2)


def trend(n):
    prices = [95] * 27 + [
        94,
        92,
        90,
        92,
        94,
        96,
        98,
        100,
        98,
        96,
        95,
        98,
        101,
        104,
        107,
        110,
    ]
    prices += [108, 106, 104, 103, 102] if n == 1 else [107, 104, 106, 103, 102]
    bars = [
        Bar(i * STEP, x - 0.25, x + 0.5, x - 1, x + 0.3, True)
        for i, x in enumerate(prices, 1)
    ]
    return bars


class ReviewOne(unittest.TestCase):
    def test_four_setups(self):
        for n in (1, 2):
            bars = trend(n)
            p, _ = decide(bars)
            self.assertEqual(p.setup, "H" + str(n))
            self.assertEqual(p.stop, 100.99)
            self.assertLessEqual(p.known_at, p.end)
            inverse = [
                Bar(b.end, 200 - b.open, 200 - b.low, 200 - b.high, 200 - b.close, True)
                for b in bars
            ]
            q, _ = decide(inverse)
            self.assertEqual(q.setup, "L" + str(n))
            self.assertEqual(q.stop, 99.01)

    def test_cannot_use_overnight_as_regular(self):
        self.assertEqual(
            evaluate(
                "QQQ",
                "stock",
                fixture(),
                0.01,
                48 * STEP,
                session=(40 * STEP, 66 * STEP),
            )[1],
            "incomplete_session",
        )
        sessions = [(a * STEP, (a + 26) * STEP) for a in (24, 120, 216)]
        stamps = [
            e
            for a, b in sessions
            for e in range(a + STEP, b + 1, STEP)
            if e <= 224 * STEP
        ]
        bars = [replace(b, end=e) for b, e in zip(fixture(), stamps[-48:])]
        self.assertEqual(
            evaluate(
                "QQQ",
                "stock",
                bars,
                0.01,
                bars[-1].end,
                history=sessions[:-1],
                session=sessions[-1],
            )[1],
            "watch_trigger",
        )
        bars[0] = replace(bars[0], end=STEP)
        self.assertEqual(
            evaluate(
                "QQQ",
                "stock",
                bars,
                0.01,
                bars[-1].end,
                history=sessions[:-1],
                session=sessions[-1],
            )[1],
            "incomplete_session",
        )

    def test_price_grid(self):
        self.assertEqual(
            evaluate("ETH", "crypto", fixture(), 1e-14, 48 * STEP)[1], "invalid_input"
        )
        # midpoint exactly on tick, despite binary floating point
        bars = [
            Bar(b.end, b.open / 100, b.high / 100, b.low / 100, b.close / 100, True)
            for b in fixture()
        ]
        bars[-8] = replace(bars[-8], low=0.952)
        bars[-10] = replace(bars[-10], high=1.052)
        p, _ = evaluate("ETH", "crypto", bars, 0.001, 48 * STEP)
        self.assertEqual(p.target, 1.002)

    def test_gap_through_goal(self):
        p, _ = decide(fixture())
        r = simulate(p, [Bar(p.expiry, 103, 104, 101, 102, True)], 0, {})
        self.assertEqual((r["entry"], r["exit"], r["reason"]), (103, 103, "gap_target"))
        self.assertLess(r["net_r"], 0)

    def test_malformed_intent(self):
        ticket = Intent("A", "SOXL", 1, 1, 1)
        self.assertFalse(
            capacity([("soxs", 1, True)], ticket, 3, complete=True, blocked=False)
        )
        for field in (
            {"state": "filled"},
            {"key": ""},
            {"direction": True},
            {"instrument": "soxl"},
        ):
            self.assertFalse(
                capacity([], replace(ticket, **field), 3, complete=True, blocked=False)
            )
        self.assertEqual(manual(replace(snap(), side=True))[0], "review")
        self.assertEqual(manual(replace(snap(), initial=101))[0], "review")


class ReviewTwo(unittest.TestCase):
    def test_revised_bar_stops_worker(self):
        with tempfile.TemporaryDirectory() as d, closing(database(d, True)) as db:
            change(db, "observe")
            k = token(db)
            q = packet()
            inspect_packet(db, k, q)
            q["now"] += 1
            self.assertEqual(inspect_packet(db, k, q)["reason"], "duplicate_or_old")
            q["bars"][-1]["high"] = 105
            self.assertEqual(
                inspect_packet(db, k, q)["reason"], "revision_conflict_stopped"
            )
            self.assertIsNone(token(db))
            self.assertEqual(hourly(db)[0]["plans"], 1)
            self.assertEqual(
                inspect_packet(db, k, packet())["reason"], "observer_stopped"
            )

    def test_stale_future_cannot_poison_scans(self):
        with tempfile.TemporaryDirectory() as d, closing(database(d, True)) as db:
            change(db, "observe")
            for now in (1, 999999):
                self.assertFalse(
                    inspect_packet(db, token(db), {**packet(), "now": now})["recorded"]
                )
            self.assertEqual(hourly(db), [])
            self.assertTrue(inspect_packet(db, token(db), packet())["recorded"])

    def test_missing_store_never_autoinitializes(self):
        with (
            tempfile.TemporaryDirectory() as d,
            self.assertRaises(sqlite3.OperationalError),
        ):
            database(d)

    def test_unverified_receipt_preserves_budget(self):
        reserved = Intent("A", "BTC", 1, 10, 1.2)
        for key, symbol, side, oid in (
            ("B", "BTC", 1, "123"),
            ("A", "ETH", 1, "123"),
            ("A", "BTC", -1, "123"),
            ("A", "BTC", 1, ""),
        ):
            with self.assertRaises(ValueError):
                receipt(reserved, key, symbol, side, oid, "filled", 10)
        self.assertEqual(reserved.outstanding, 1.2)
        self.assertFalse(
            capacity(
                [("BTC", reserved.outstanding, True)],
                Intent("B", "ETH", -1, 10, 1),
                2,
                complete=True,
                blocked=False,
            )
        )

    def test_manual_ratchet_and_resize(self):
        for side in (-1, 1):
            for delta in (1.11, 2.1, 10.54):
                existing = replace(
                    snap(side),
                    quote=100 + side * delta,
                    source="guard",
                    order_units=4,
                    order_price=100,
                    tightest=100,
                )
                action, px, qty = manual(existing)
                self.assertEqual((action, qty), ("model_tighten_or_resize", 5))
                self.assertGreaterEqual(side * (px - 100), 0)
                self.assertGreaterEqual(side * (existing.quote - px), 0.099999)
                self.assertEqual(
                    manual(
                        replace(existing, order_units=5, order_price=px, tightest=px)
                    )[0],
                    "hold",
                )

    def test_planned_room_only_uses_plan(self):
        r = {"trigger": 100, "stop": 99, "target": 102, "side": 1}
        self.assertLess(room_at_signal(r), 2)
        self.assertGreater(room_at_signal(dict(r, target=103)), 2)
        self.assertEqual(
            room_at_signal(r), room_at_signal(dict(r, entry=102, exit=103, net_r=99))
        )


if __name__ == "__main__":
    unittest.main()
