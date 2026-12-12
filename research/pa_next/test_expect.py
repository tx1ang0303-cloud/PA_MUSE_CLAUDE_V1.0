import unittest
from dataclasses import replace

import numpy as np

from archive import utc
from channel import DAY, WEEK, monday, opening, period, plans
from entry_gate import Archive, Observation
from minute import FEE, lock_level, walk
from test_allocation import T, request
from test_minute import SPEC
from waves import sessions

ASOF = utc("2026-10-19") // 1000
CELL = ("crypto", "follow", 1)


def obs(k=32):
    return [
        Observation(
            f"key_{i}",
            *CELL,
            ASOF - (i // 4 + 1) * WEEK + i % 4 * 60,
            ASOF - (i // 4 + 1) * WEEK + DAY,
            0.4,
            0.35,
        )
        for i in range(k)
    ]


class Admission(unittest.TestCase):
    def test_protects_after_close_not_intrabar(self):
        bars = [(T + i * 60, 100, 100.9, 99.1, 100.8, 2) for i in range(15)]
        bars.append((T + 900, 100.8, 100.9, 100.1, 100.3, 2))
        a = walk(
            request().plan, 102, 0.01, bars, {}, "swing", owner="system", secure=True
        )
        self.assertEqual(a["exit_end"], T + 960)
        self.assertGreater(a["stop"], 100.4)
        self.assertGreaterEqual(a["net_r"], a["peak_r"] / 2)

    def test_floor_excludes_manual(self):
        with self.assertRaises(ValueError):
            walk(
                request().plan, 102, 0.01, [], {}, "swing", owner="manual", secure=True
            )
        with self.assertRaises(ValueError):
            walk(
                request().plan, 102, 0.01, [], {}, "fixed", owner="system", secure=True
            )

    def test_floor_rounds_towards_profit(self):
        for d in (1, -1):
            for gross, remain in [(0.0, 1.0), (0.85, 0.5)]:
                x = lock_level(d, 100.0, gross, 0.09, 0.02, remain, 1.75, 0.01)
                actual = gross - 0.09 - 0.02 + remain * (d * (x - 100) - x * FEE)
                self.assertGreaterEqual(actual, 0.875)
                self.assertLess(actual, 0.886)

    def test_first_stock_bar(self):
        t = utc("2026-06-01") // 1000
        stamps = sorted(sessions())
        i = next(i for i, a in enumerate(stamps) if a > t and a - stamps[i - 1] > 900)
        q = np.array(
            [
                [stamps[i - 1], 99, 101, 99, 100, 10],
                [stamps[i], 102, 105, 101, 104.8, 10],
            ]
        )
        r = opening(q, "ABC", SPEC)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0].family, "follow")
        self.assertEqual(r[0].plan.end, stamps[i] + 900)
        q[1, 4] = 101.1
        q[1, 1] = 104.5
        self.assertEqual(opening(q, "ABC", SPEC)[0].family, "failure")
        self.assertEqual(opening(q[1:], "ABC", SPEC), [])

    def test_frozen(self):
        a = Archive(obs())
        e = a.score(ASOF, *CELL)
        self.assertTrue(e.accepts(ASOF, *CELL))
        self.assertIs(a.score(ASOF + WEEK - 1, *CELL), e)
        self.assertFalse(e.accepts(ASOF + WEEK, *CELL))
        self.assertFalse(e.accepts(ASOF - 1, *CELL))
        self.assertFalse(e.accepts(ASOF, "stock", "follow", 1))
        self.assertFalse(e.accepts(ASOF, *CELL, policy="other"))

    def test_monday(self):
        self.assertEqual(monday(ASOF - 1), ASOF - WEEK)
        self.assertEqual(monday(ASOF), ASOF)

    def test_no_holdout(self):
        a = Archive(obs()).score(ASOF, *CELL)
        b = Archive(
            obs() + [replace(o, reserved=True, net=-500, pressure=-600) for o in obs()]
        ).score(ASOF, *CELL)
        self.assertEqual(a, b)
        self.assertFalse(
            Archive([replace(o, reserved=True) for o in obs()])
            .score(ASOF, *CELL)
            .accepts(ASOF, *CELL)
        )

    def test_purge(self):
        z = obs()
        a = Archive(z).score(ASOF, *CELL)
        for t in (ASOF - 4 * DAY, ASOF - 1, ASOF + WEEK, ASOF - 26 * WEEK - 1):
            r = replace(
                z[0], signal=t, settled=t + 1, key="later", net=-100, pressure=-101
            )
            self.assertEqual(a, Archive(z + [r]).score(ASOF, *CELL))

    def test_missing_and_unresolved(self):
        z = obs()
        for changes in (
            dict(settled=ASOF),
            dict(valid=False),
            dict(pressure=1.0),
            dict(pressure=float("nan")),
        ):
            e = Archive(z + [replace(z[0], key="missing", **changes)]).score(
                ASOF, *CELL
            )
            self.assertFalse(e.accepts(ASOF, *CELL))
            self.assertEqual(e.state, "unverified")

    def test_support(self):
        self.assertFalse(Archive(obs(29)).score(ASOF, *CELL).accepts(ASOF, *CELL))
        z = obs()
        self.assertFalse(
            Archive([replace(o, signal=z[0].signal, settled=z[0].settled) for o in z])
            .score(ASOF, *CELL)
            .accepts(ASOF, *CELL)
        )
        with self.assertRaises(ValueError):
            Archive(z + z)

    def test_pressure(self):
        e = Archive([replace(o, pressure=-0.001) for o in obs()]).score(ASOF, *CELL)
        self.assertTrue(e.accepts(ASOF, *CELL, policy="mean"))
        self.assertEqual(e.state, "stress_failed")
        self.assertFalse(e.accepts(ASOF, *CELL))

    def test_concentration(self):
        z = obs()
        x = [
            replace(o, net=1 if i < 4 else 0.01, pressure=0.95 if i < 4 else -0.02)
            for i, o in enumerate(z)
        ]
        e = Archive(x).score(ASOF, *CELL)
        self.assertGreater(e.stress_total, 0)
        self.assertEqual(e.state, "uncertain")

    def test_truncated_close(self):
        raw = np.array([[ASOF + 900 * i, 100, 102, 99, 101, 15] for i in range(33)])
        t = period(raw, False)
        self.assertEqual(len(t), 2)
        self.assertEqual(t.iloc[0].end, ASOF + 14400)
        self.assertEqual(len(period(np.delete(raw, 2, axis=0), False)), 1)

    def test_explanation_signal(self):
        raw = []
        for i in range(25):
            o, h, l, c = 100, 104, 94, 99
            if i == 18:
                o, h, l, c = 102, 105, 101, 104.2
            if i == 19:
                o, h, l, c = 104.1, 106.5, 103, 106
            for k in range(16):
                raw.append([ASOF + i * 14400 + k * 900, o, h, l, c, 50])
        z = plans(np.array(raw), "BTC", "crypto", SPEC, 2026)
        self.assertEqual(z[0].family, "follow")
        self.assertEqual(z[0].plan.end, ASOF + 20 * 14400)
        self.assertGreater(z[0].partial, z[0].plan.entry)
        self.assertLess(z[0].plan.stop, 103.0)
        self.assertEqual(
            z[0], plans(np.array(raw[:320]), "BTC", "crypto", SPEC, 2026)[0]
        )
        self.assertEqual([], plans(np.array(raw[:319]), "BTC", "crypto", SPEC, 2026))
