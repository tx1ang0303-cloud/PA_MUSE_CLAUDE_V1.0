import unittest
from dataclasses import asdict, replace

from allocation import Scored, comparable, quality
from channel import DAY, WEEK, monday
from minute import walk
from stage_exit import Stages
from stage_rank import FEATURES, Record, stock_ends, train
from test_allocation import T, request


def simulate(rows, method="trim", d=1, trace=None, fees=None):
    bars = [(T + i * 60, *r) for i, r in enumerate(rows)]
    p = request(side=d).plan
    return walk(
        p,
        100 + 2 * d,
        0.01,
        bars,
        fees or {},
        "swing",
        owner="system",
        order="capped",
        hours=72,
        funding_guard=True,
        premise=100.0,
        stage_rule=method,
        trace=trace,
    )


FIRST = [(100, 100.2, 99.75, 100, 1)]
RED = FIRST + [(99.5, 99.6, 99.3, 99.5, 1)] * 29
GOAL = (100.0, 104.1, 100.0, 104.0, 1)


class StageTest(unittest.TestCase):
    def test_minute_lock_after_close_only(self):
        for d in (-1, 1):
            q = 100 + 1.7 * d
            rows = FIRST + [(q, q + 0.05, q - 0.05, q, 1), (q, 102.0, 98.0, 100.0, 1)]
            a = simulate(rows, "minute_lock", d)
            baseline = simulate(rows, "ladder", d)
            self.assertGreater(a["peak_r"], 1.0)
            self.assertGreaterEqual(a["stress_r"], a["peak_r"] / 2)
            self.assertLess(baseline["net_r"], 0)
            self.assertEqual(a["exit_end"], baseline["exit_end"])

    def test_minute_lock_does_not_protect_unclosed_wick(self):
        rows = FIRST + [(100.0, 101.9, 99.9, 100.0, 1), (100.0, 100.0, 98.0, 99.0, 1)]
        a = simulate(rows, "minute_lock")
        self.assertIsNone(a["floor_r"])
        self.assertLess(a["net_r"], 0.0)

    def test_trim_once_after_two_closes_no_second_sale(self):
        a = simulate(RED + [(99.55, 99.65, 99.5, 99.6, 1), GOAL])
        self.assertEqual(a["trim"], T + 1800)
        self.assertEqual(a["trim_px"], 99.55)
        self.assertGreater(a["milestone"], a["trim"])
        self.assertEqual(a["first"], 0)
        self.assertAlmostEqual(
            a["gross_r"] * a["unit"], (99.55 + 104.0) / 2 - a["entry"]
        )

    def test_gap_before_loss_cut(self):
        a = simulate(RED + [(98.0, 98.5, 97.0, 98.0, 1)])
        self.assertEqual((a["reason"], a["trim"]), ("gap_stop", 0))
        self.assertEqual(a["overrun"], 1)

    def test_no_cut_if_recovered(self):
        self.assertEqual(simulate(RED + [GOAL])["trim"], 0)

    def test_delay_no_volume(self):
        a = simulate(
            RED + [(99.25, 99.25, 99.25, 99.25, 0), (99.5, 99.7, 98.0, 99.0, 1)]
        )
        self.assertEqual((a["zero"], a["trim"]), (1, T + 1860))

    def test_loss_not_enough(self):
        self.assertEqual(
            simulate(
                FIRST
                + [(99.5, 99.6, 99.3, 99.5, 1)] * 14
                + [(99.3, 99.4, 98.7, 99.0, 1)]
            )["trim"],
            0,
        )

    def test_no_loss_trim_in_ladder(self):
        self.assertEqual(
            simulate(RED + [(99.55, 99.65, 99.5, 99.6, 1), GOAL], "ladder")["trim"], 0
        )

    def test_gross_profit_without_net_threshold(self):
        a = simulate(
            FIRST
            + [(101.0, 101.1, 100.8, 101.0, 1)] * 14
            + [(101.0, 101.2, 98.0, 99.0, 1)],
            "ladder",
        )
        self.assertIsNone(a["floor_r"])
        self.assertEqual(a["stop"], 99.0)

    def test_ladder_before_exit(self):
        for d in (1, -1):
            for gain, expect in [(1.1, -0.5), (1.9, 0.5)]:
                trace = []
                q = 100 + d * gain
                path = (
                    FIRST
                    + [(q, q + 0.02, q - 0.02, q, 1)] * 14
                    + [(q, 102.1, 97.9, 100.0, 1)]
                )
                a = simulate(path, "ladder", d, trace)
                self.assertEqual(a["reason"], "stop")
                self.assertEqual(trace[-2][4], None)
                self.assertEqual(trace[-1][0], T + 900)
                self.assertGreaterEqual(a["stress_r"], expect)
                self.assertGreaterEqual(a["floor_r"], expect)
                self.assertGreaterEqual(a["stress_r"], a["floor_r"])
                self.assertTrue(all(d * (r[3] - r[2]) >= 0 for r in trace))

    def test_first_locks_charged_half(self):
        for d in (1, -1):
            q = 100 + 2 * d
            a = simulate(
                FIRST + [(q, q + 0.1, q - 0.1, q, 1), (q, 103.0, 97.0, 100.0, 1)],
                "milestone",
                d,
            )
            self.assertEqual(a["first"], T + 60)
            self.assertGreaterEqual(a["stress_r"], a["floor_r"])
            self.assertAlmostEqual(
                a["floor_r"] * a["unit"],
                0.5 * (d * (q - a["entry"]) - 0.0014 * (q + a["entry"])),
            )

    def test_crossed_cost_guard_waits_until_open(self):
        a = simulate(
            FIRST + [(100, 102.3, 99.5, 99.8, 1), (99.65, 100.0, 99.0, 99.7, 1)],
            "ladder",
        )
        self.assertEqual(a["final_px"], 99.65)
        self.assertEqual(a["reason"], "crossed_guard")
        self.assertLess(a["stress_r"], a["floor_r"])

    def test_invalid_stages(self):
        for x in (float("inf"), 0.0, float("nan"), -1):
            with self.assertRaises(ValueError):
                Stages(1, 10, 1, x, 0.01, 0.0007)
        with self.assertRaises(ValueError):
            simulate(FIRST + [GOAL], "invalid")
        with self.assertRaises(ValueError):
            walk(
                request().plan,
                102,
                0.01,
                [],
                {},
                "swing",
                owner="manual",
                order="capped",
                funding_guard=True,
                premise=100.0,
            )


class RankTest(unittest.TestCase):
    def setUp(self):
        self.start = monday(1760000000)
        self.x = (0.01,) * len(FEATURES)
        self.rows = []
        for i in range(80):
            t = self.start - (i // 8 + 1) * WEEK
            self.rows.append(Record(str(i), "crypto", t, t + 3600, False, self.x, 0.15))
        p = request().plan
        t = self.start + 900
        self.p = replace(
            p,
            end=t,
            key=p.key.replace(str(T), str(t)),
            expiry=t + 900,
            decision_time=t,
            known_at=t,
        )

    def fit(self, records):
        return train(records, self.start, "crypto", "swing")

    def test_isolation(self):
        extras = []
        old = self.rows[0]
        for change in (
            dict(reserved=True),
            dict(settled=self.start),
            dict(signal=self.start - 4 * DAY, settled=self.start - 3 * DAY),
            dict(market="stock"),
            dict(missing=1),
            dict(signal=self.start - 53 * WEEK),
        ):
            extras.append(replace(old, key="wrong", stress=-1.0, **change))
        m = self.fit(self.rows + extras)
        self.assertEqual(m.size, 80)
        value, se, order = m.predict(self.p, self.x)
        self.assertAlmostEqual(value, 0.15)
        self.assertAlmostEqual(se, 0)
        self.assertGreater(quality(order), 0)
        self.assertEqual(quality(replace(order, grade=True)), 0)
        self.assertEqual(quality(replace(order, asof=self.start - 1)), 0)
        self.assertFalse(comparable(order, self.p))
        self.assertFalse(comparable(order, replace(order, model="staged")))

    def test_sparse_bad_and_negative(self):
        self.assertIsNone(self.fit(self.rows[:59]))
        with self.assertRaises(ValueError):
            self.fit(self.rows + self.rows[:1])
        with self.assertRaises(ValueError):
            self.fit(
                self.rows + [replace(self.rows[-1], key="bad", stress=float("nan"))]
            )
        self.assertIsNone(
            self.fit([replace(r, stress=-0.1) for r in self.rows]).predict(
                self.p, self.x
            )[2]
        )

    def test_crowding_keeps_timestamp_weight(self):
        refs = [
            replace(r, stress=(0.15 if r.signal == self.rows[0].signal else 0.4))
            for r in self.rows
        ]
        many = refs + [replace(refs[0], key="dup" + str(i)) for i in range(50)]
        self.assertAlmostEqual(self.fit(many).coeff[0], self.fit(refs).coeff[0])

    def test_score_cannot_be_reused(self):
        m = self.fit(self.rows)
        with self.assertRaises(ValueError):
            m.predict(replace(self.p, end=self.start + WEEK), self.x)
        q = Scored(**asdict(self.p), asof=self.start, grade=0, model="swing")
        self.assertEqual(quality(q), 0)

    def test_stock_calendar_skips_closure(self):
        keys = sorted(stock_ends())
        pairs = [(a, b) for a, b in zip(keys, keys[1:]) if b - a > 86400]
        self.assertGreater(len(pairs), 30)
        self.assertTrue(all(stock_ends()[b] == stock_ends()[a] + 1 for a, b in pairs))
