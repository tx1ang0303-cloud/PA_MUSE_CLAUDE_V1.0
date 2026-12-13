"""Adversarial checks for session boundaries, mirrors, one-shot entries and leakage."""

import unittest
from types import SimpleNamespace

import numpy as np

from session_setup import WINDOWS, assess, complete, scan
from session_study import select, starts
from session_verify import price_test


def sample(hold=False, short=False):
    t = WINDOWS["past"][0]
    data = np.array(
        [[t + (i + 1) * 14400, 101, 105, 95, 102, 1000, i, 0] for i in range(18)], float
    )
    a, b, z = np.split(data, 3)
    if hold:
        b[:, 1:5] = [102, 119, 98, 112]
        z[0, 1:5] = [106, 108, 104, 107]
    else:
        b[:, 1:5] = [101, 115, 95, 106]
        z[0, 1:5] = [95, 97, 94, 96]
    if short:
        data[:, 1:5] = 220 - data[:, [1, 3, 2, 4]]
    return a, b, z


def decide(a, b, z, owner="system"):
    return assess("BTC", "crypto", 0.01, a, b, z, owner=owner)


class Session(unittest.TestCase):
    def test_mirrors(self):
        for hold in (True, False):
            for short in (True, False):
                a, b, z = sample(hold, short)
                r = decide(a, b, z[:1])
                self.assertEqual(r["side"], -1 if short else 1)
                self.assertEqual(r["family"], "hold" if hold else "fade")
                self.assertEqual(r["expiry"], r["end"] + 900)
                price_test(r, np.vstack((a, b, z)), 0.01)
                with self.assertRaises(ValueError):
                    price_test(
                        dict(r, entry=r["entry"] + 0.01), np.vstack((a, b, z)), 0.01
                    )

    def test_levels(self):
        a, b, z = sample()
        r = decide(a, b, z[:1])
        self.assertEqual(
            (r["entry"], r["stop"], r["partial"], r["target"]), (97.01, 93.99, 105, 115)
        )
        a, b, z = sample(True)
        r = decide(a, b, z[:1])
        self.assertEqual(
            (r["entry"], r["stop"], r["partial"], r["target"]),
            (108.01, 103.99, 119, 133),
        )

    def test_strict_rejection(self):
        a, b, z = sample()
        z[0, 3] = 95
        self.assertIsNone(decide(a, b, z[:1]))
        z[0, 1:5] = [94, 96, 93, 95]
        self.assertIsNone(decide(a, b, z[:1]))

    def test_counter(self):
        a, b, z = sample()
        a[:, 1:5] = [110, 117, 107, 112]
        b[:, 1] = 109
        self.assertEqual(decide(a, b, z[:1])["family"], "counter")
        b[-1, 4] = 107
        self.assertEqual(decide(a, b, z[:1])["family"], "fade")

    def test_no_second_try(self):
        a, b, z = sample(True)
        z[1, 1:5] = z[0, 1:5]
        z[0, 1:5] = [107, 109, 105, 106]
        self.assertIsNone(decide(a, b, z[:1]))
        self.assertIsNone(decide(a, b, z[:2]))

    def test_two_levels(self):
        a, b, z = sample(True)
        b[:, 3] = 104.75
        self.assertIsNone(decide(a, b, z[:1]))

    def test_no_lookahead(self):
        a, b, z = sample(True)

        def read():
            return list(scan(np.vstack((a, b, z)), "BTC", "crypto", 0.01, "past"))

        r = read()[0]
        z[1:, 1:5] = [102, 117, 95, 105]
        self.assertEqual(r, read()[0])
        self.assertEqual(r["known_at"], z[0, 0])

    def test_day_cut_and_first(self):
        a, b, z = sample(True)
        z[5, 1:5] = z[0, 1:5]
        z[:5, 1:5] = [109, 115, 107, 111]
        self.assertIsNone(decide(a, b, z))
        self.assertFalse(complete(b[:-1], False))
        self.assertIsNone(decide(a, b[1:], z))

    def test_bad_data(self):
        for j in (5, 6):
            a, b, z = sample(True)
            b[2, j] = 0
            self.assertIsNone(decide(a, b, z[:1]))
        a, b, z = sample()
        with self.assertRaises(ValueError):
            decide(a, b, z[:1], "manual")

    def test_stock_session(self):
        a, b, z = sample(True)

        def resize(y, i):
            q = np.vstack((y, y[:1]))
            q[:, 0] = a[0, 0] + i * 86400 + np.arange(7) * 1800
            q[:, 6] = np.arange(7) + i * 7
            q[:, 7] = q[-1, 0] - 900
            return q

        x, y, w = [resize(g, i) for i, g in enumerate((a, b, z))]
        self.assertTrue(complete(x, True))
        r = assess("MU", "stock", 0.01, x, y, w[:1], owner="system")
        self.assertEqual(r["exit_by"], int(w[-1, 0] - 900))
        w[4, 1:5] = w[0, 1:5]
        w[:4, 1:5] = [108, 110, 106, 109]
        self.assertIsNone(assess("MU", "stock", 0.01, x, y, w[:5], owner="system"))

    def test_transfer_dates(self):
        self.assertEqual(len(starts("transfer")), 6)
        for n, (a, b) in WINDOWS.items():
            self.assertEqual(starts(n)[0], a)
            self.assertTrue(all(a <= x < b for x in starts(n)))

    def test_filter_does_not_consult_outcome(self):
        db = SimpleNamespace(
            table={
                k: dict(period="past", family=k) for k in ["hold", "fade", "counter"]
            },
            plans={k: SimpleNamespace(key=k) for k in ["hold", "fade", "counter"]},
            pending={},
            events={"plain": {"counter": "profit"}},
        )
        v = select(db, "past", "aligned")
        self.assertEqual([p.key for p in v.seq], ["hold", "fade"])
        self.assertFalse(v.entries)

    def test_exit_on_next_minute(self):
        from lock_depth import Execution

        t = 1800000000
        p = SimpleNamespace(
            key="abc", market="stock", side=1, expiry=t + 900, symbol="MU"
        )

        def shot(at):
            return {
                250: dict(
                    symbol="MU",
                    at=at,
                    last=at - 5,
                    changes=1,
                    snapshot=at - 3000,
                    bids=[[91, 2]],
                    asks=[[92, 2]],
                )
            }

        k = ("abc", "plain")
        quotes = {
            (*k, "entry"): shot(t * 1000 + 500),
            (*k, "exit"): shot((t + 120) * 1000 + 200),
        }
        raw = dict(
            key="abc",
            entry_time=t,
            entry=93,
            first=0,
            trim=0,
            exit_end=t + 120,
            final_px=91,
            reason="stop",
            unit=2,
            carry_r=0,
        )
        normal = Execution(quotes, "plain", 14, 250, rules=("plain",))
        with self.assertRaises(ValueError):
            normal(p, raw, 1)
        delayed = Execution(quotes, "plain", 14, 250, rules=("plain",), rollover=True)
        res = delayed(p, raw, 1)
        self.assertEqual(res["exit_end"], t + 180)
        self.assertEqual(raw["exit_end"], t + 120)
        self.assertAlmostEqual(res["net_r"], (-1 - 0.0014 * 183) / 2)

    def test_depth_requires_both_clocks(self):
        from window_account import run

        for arrival, execution in [(None, None), (True, None), (None, True)]:
            with self.assertRaises(ValueError):
                run(
                    [],
                    {},
                    {},
                    {},
                    {},
                    {},
                    arrivals_test=arrival,
                    execution=execution,
                    paired_depth=True,
                )

    def test_stock_crossing_entry_cannot_improve_fill(self):
        from lock_depth import Execution

        t = 1800000000
        p = SimpleNamespace(
            key="abc", market="stock", side=-1, expiry=t + 900, symbol="MU"
        )
        at = t * 1000 + 60100
        s = dict(
            symbol="MU",
            at=at,
            last=at - 5,
            changes=1,
            snapshot=at - 100,
            bids=[[91, 2]],
            asks=[[92, 2]],
        )
        engine = Execution(
            {("abc", "plain", "entry"): {250: s}},
            "plain",
            14,
            250,
            rules=("plain",),
            rollover=True,
        )
        self.assertIsNone(
            engine(p, dict(key="abc", entry_time=t, entry=90, first=0, trim=0), 1)
        )
        self.assertEqual(engine.log[0]["status"], "cross_minute")
