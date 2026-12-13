"""PA50 adversarial clocks, mirror symmetry, settlement and independent ledger tests."""

import unittest
from dataclasses import replace
from hashlib import sha256

import numpy as np

from context50 import (
    FIELDS,
    VARIANTS,
    action,
    describe,
    firm,
    fit,
    forecast,
    outcomes,
    pushes,
    stressed,
)
from context_checks import realized, records
from context_single import differences, window
from context_study import build_book, protocol
from recent_inputs import SHIFT
from room_forecast import cutoff
from test_pull import case


def fixture(d=1):
    p = case(d)[0]
    start = p.end - 6 * 900
    a = start - 86400

    def row(t, o, h, l, c):
        return (
            [t, o, h, l, c, 100]
            if d == 1
            else [t, 200 - o, 200 - l, 200 - h, 200 - c, 100]
        )

    old = np.array([row(a + i * 900, 94, 105, 90, 103) for i in range(26)], float)
    now = np.array(
        [
            row(start + i * 900, 105 + i, 106 + i, 104.95 + i, 105.9 + i)
            for i in range(6)
        ],
        float,
    )
    return p, old, now, (a, a + 23400, start)


def history(n=100):
    rows = []
    labels = {}
    for i in range(n):
        k = str(i)
        r = dict.fromkeys(FIELDS, 1)
        r.update(key=k, stamp=SHIFT - 1800, rank=1, n=15, valid=1)
        rows.append(r)
        labels[k] = {"ordinary": 0.25, "protected": -0.15, "settled": SHIFT - 60}
    return rows, labels


class Context(unittest.TestCase):
    def test_protocol(self):
        protocol()

    def test_mirrored(self):
        a, b = [describe(*fixture(d), owner="system") for d in (1, -1)]
        self.assertEqual(a, b)
        self.assertEqual(a["hold"], 1)
        self.assertEqual(a["follow"], 1)
        self.assertEqual(a["strong_prior"], 1)

    def test_prior_resistance_or_support(self):
        for d in (1, -1):
            p, b, t, h = fixture(d)
            b[-1, 2 if d == 1 else 3] = 115 if d == 1 else 85
            x = describe(p, b, t, h, owner="system")
            self.assertEqual((x["blocked"], x["clean"], x["hold"]), (1, 0, 0))
            b[-1, 2 if d == 1 else 3] = p.partial
            self.assertEqual(describe(p, b, t, h, owner="system")["blocked"], 0)

    def test_countertrend_needs_two_pushes(self):
        p, b, t, h = fixture()
        r = replace(p, setup="range_failure")
        self.assertFalse(describe(r, b, t, h, owner="system")["hold"])
        t[2, 3] = 101
        x = describe(r, b, t, h, owner="system")
        self.assertEqual((x["down"], x["hold"]), (2, 1))

    def test_third_push_blocks(self):
        p, b, t, h = fixture()
        t[1, 1:5] = [105, 106, 103, 104]
        t[3, 1:5] = [106, 107, 104, 105]
        x = describe(p, b, t, h, owner="system")
        self.assertEqual((x["up"], x["clean"], x["hold"]), (3, 0, 0))

    def test_ties_do_not_create_extrema(self):
        self.assertEqual(pushes([3, 3, 3, 4], [3, 2, 1, 4]), 2)
        self.assertEqual(pushes([3, 4, 5], [3, 2, 1]), 1)
        self.assertEqual(pushes([3, 4, 4, 5, 5, 8], [3, 3, 1, 5, 2, 7]), 3)

    def test_random_leg_recount(self):
        rng = np.random.default_rng(29)
        for _ in range(100):
            hi = rng.integers(0, 10, 16).tolist()
            cl = (np.array(hi) - rng.integers(0, 4, 16)).tolist()
            self.assertEqual(pushes(hi, cl), records(hi, cl))

    def test_body_and_close_requirements(self):
        self.assertTrue(firm(1, 4, 0, 3))
        self.assertFalse(firm(2, 4, 0, 3))
        self.assertFalse(firm(2, 2, 2, 2))

    def test_missing_previous(self):
        p, b, t, h = fixture()
        b[:, 5] = 0
        q = describe(p, b, t, h, owner="system")
        self.assertEqual((q["valid"], q["hold"], q["clean"]), (0, 0, 0))

    def test_reject_inconsistent_clocks(self):
        p, b, t, h = fixture()
        for prev, now in ((b[:-1], t), (b, t[1:]), (b, np.vstack([t, t[-1]]))):
            with self.assertRaises(ValueError):
                describe(p, prev, now, h, owner="system")
        b[1, 0] += 60
        with self.assertRaises(ValueError):
            describe(p, b, t, h, owner="system")

    def test_reject_non_system(self):
        for owner in ("manual", "mixed", "unknown", None):
            with self.assertRaises(ValueError):
                describe(*fixture(), owner=owner)

    def test_routes(self):
        r = {"hold": "1", "clean": "1", "accept": "1", "choose": "0"}
        self.assertEqual(
            [action(r, v) for v in VARIANTS],
            [(True, a) for a in (True, False, True, True, True, False, False, False)],
        )
        with self.assertRaises(ValueError):
            action(r, "production")
        self.assertEqual(action(dict(r, hold=0), "hold_only"), (False, False))
        self.assertEqual(action(dict(r, accept=0), "selective"), (False, False))

    def test_only_closed_primary_labels(self):
        rows, y = history(105)
        rows[100]["valid"] = 0
        rows[101]["rank"] = 13
        y["102"]["settled"] = SHIFT
        rows[103]["n"] = 14
        rows[104]["stamp"] = SHIFT
        meta, model = fit(rows, y, SHIFT)
        self.assertEqual(meta["count"], 100)
        self.assertEqual(
            meta["digest"],
            sha256("\n".join(sorted(map(str, range(100)))).encode()).hexdigest(),
        )
        np.testing.assert_allclose(model(dict(rows[0], stamp=SHIFT)), [0.25, -0.15])

    def test_insufficient_data_blocks_model_only(self):
        rows, y = history(99)
        r = dict(rows[0], stamp=SHIFT)
        scores, meta = forecast([r], rows, y)
        self.assertEqual(meta[0]["count"], 99)
        self.assertEqual(scores[0]["accept"], 0)
        self.assertEqual(scores[0]["choose"], 0)
        self.assertIsNone(scores[0]["ordinary_hat"])

    def test_freeze(self):
        rows, y = history(101)
        for t in (SHIFT, SHIFT + 365 * 86400):
            self.assertEqual(cutoff(t), SHIFT)
        r = dict(rows[0], stamp=SHIFT + 86400)
        y["100"]["settled"] = SHIFT
        first = forecast([r], rows, y)
        y["100"].update(ordinary=10, protected=-1)
        self.assertEqual(first, forecast([r], rows, y))

    def test_later_protection_invalid(self):
        with self.assertRaises(ValueError):
            outcomes(
                {"union": {"x": {"exit_end": 1}}, "slice_sync": {"x": {"exit_end": 2}}}
            )

    def test_stressed_both_legs(self):
        for d in (-1, 1):
            e = {
                "entry": 100,
                "side": d,
                "first": 0,
                "trim": 60,
                "trim_px": 100,
                "final_px": 101,
                "unit": 1,
                "reason": "stop",
                "slice_time": 60,
                "slice_px": 100,
                "carry_r": 0.003,
                "net_r": d * 0.5 - 0.0007 * 200.5 - 0.003,
                "cost_r": 0.0007 * 200.5,
            }
            self.assertAlmostEqual(stressed(e), realized(e))
            self.assertAlmostEqual(
                stressed(e), d * 0.5 - 0.0019 * 200.5 - 0.003 - 0.0005 * 100.5
            )

    def test_no_path_selection_by_result(self):
        book = {"union": {"k": -1}, "slice_sync": {"k": 1}}
        r = {"k": {"hold": 1, "clean": 1, "accept": 1, "choose": 0}}
        self.assertEqual(build_book(book, r)["context"]["k"], -1)
        self.assertEqual(build_book(book, r)["forecast"]["k"], 1)

    def test_split_window(self):
        a = [{"entry_time": SHIFT - 60, "exit_end": SHIFT + 60, "net": 3}]
        self.assertEqual(
            window(
                np.array([SHIFT - 60, SHIFT, SHIFT + 60]),
                np.array([500.0, 501.0, 503.0]),
                a,
            ),
            (0, 2),
        )
        self.assertEqual(
            window(np.array([SHIFT + 1]), np.array([500.0]), []), (None, None)
        )

    def test_growth_diagnostic(self):
        x = {"key": "a", "qty": 1, "net": -1, "entry_time": 60}
        y = {"key": "b", "qty": 1, "net": 0.4, "entry_time": 60}
        z = {"key": "c", "qty": 1, "net": -0.6, "entry_time": 60}
        before = [x, y]
        after = [dict(x, qty=2, net=-2), z]
        q = differences(before, after, before, after)
        self.assertEqual((q["new_reservations"], q["larger"], q["worse"]), (1, 1, 2))
        self.assertAlmostEqual(q["extra_net"] + q["lost_net"] + q["resize"], -2)
