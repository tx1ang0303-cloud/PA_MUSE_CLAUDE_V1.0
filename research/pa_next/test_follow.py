import unittest

import numpy as np

from follow import BASE, EXTRA, Gate, ProbeDelay, decide, lock_clock
from follow_guard import NetGuard
from follow_verify import clocks, conversion
from minute import walk
from test_timing import T, example
from window_order import Pending


def scenario(side=1):
    p = example(side)[0]
    b = np.array(
        [[T + j * 60, 102, 102.5, 101, 102.2, 2000] for j in range(-15, 15)], float
    )
    b[15, 1:5] = [102, 104, 101, 103.1]
    b[16, 1:5] = [103.01, 104, 102, 103.5]
    b[17, 1:5] = [102, 104, 101, 103]
    if side == -1:
        b[:, 1:5] = 200 - b[:, [1, 3, 2, 4]]
    return p, b


def read(p, b, m="confirm"):
    return decide(p, m, b, owner="system")


class Follow(unittest.TestCase):
    def test_later_swap_precedes_expiry(self):
        rows = [
            dict(seed="1", old="A", new="B", start=0, ack=60, outcome="confirmed"),
            dict(seed="1", old="B", new="C", start=60, ack=120, outcome="confirmed"),
        ]
        fills = [
            dict(seed="1", mode="fifo", key="A", net="10"),
            dict(seed="1", mode="swap", key="C", net="12"),
        ]
        v = conversion(
            rows, fills, {"B": {"reason": "expired"}}, {"C": {"entry_time": 120}}
        )
        self.assertEqual(v["reasons"], {"superseded": 1, "filled": 1})
        self.assertEqual(v["displaced"], {"confirmed": 1})
        self.assertEqual(v["extra"], {"C": 1})

    def test_ambiguous_cancel_preserves_reservation(self):
        rows = [
            dict(seed="2", old="A", new="B", start=0, ack=60, outcome="confirmed"),
            dict(seed="2", old="B", new="D", start=60, ack=120, outcome="uncertain"),
        ]
        fills = [dict(seed="2", mode="swap", key="B", net="1")]
        v = conversion(rows, fills, {}, {"B": {"entry_time": 60}})
        self.assertEqual(v["reasons"], {"filled": 1})

    def test_order_clock_mirror(self):
        for d in (1, -1):
            p, b = scenario(d)
            self.assertEqual(read(p, b, "focus").hit, T)
            self.assertEqual(read(p, b).hit, T + 60)
            self.assertEqual(read(p, b, "follow").hit, T + 120)
            self.assertEqual(read(p, b, "recover").reason, "not_failed")
            for m, (source, _) in EXTRA.items():
                self.assertEqual(read(p, b, m), read(p, b, source))

    def test_boundary_and_recovery(self):
        p, b = scenario()
        b[15, 4] = 103
        self.assertEqual(read(p, b).reason, "weak")
        self.assertEqual(read(p, b, "recover").hit, T + 120)
        self.assertEqual(read(p, b, "either").arm, T + 120)
        self.assertEqual(read(p, b, "delay").hit, T + 60)

    def test_midpoint(self):
        p, b = scenario()
        b[15, 2:5] = [104, 101, 102.5]
        b[16, 2:5] = [104, 102.5, 103.25]
        self.assertEqual(read(p, b, "recover").arm, T + 120)

    def test_skip_no_volume(self):
        p, b = scenario()
        b[15, 5] = 0
        self.assertEqual(read(p, b).hit, T + 120)
        b[15, 5] = 2000
        b[16, 5] = 0
        self.assertEqual(read(p, b, "follow").reason, "stall")

    def test_stop_first(self):
        p, b = scenario()
        b[15, 3] = p.stop
        self.assertEqual(read(p, b).reason, "broken")
        self.assertEqual(read(p, b, "focus").hit, T)
        b[15, 3] = 101
        b[16, 1:5] = [102, 102.1, p.stop, 102]
        self.assertEqual(read(p, b).reason, "broken")

    def test_entry_stop_same_minute(self):
        p, b = scenario()
        b[16, 3] = p.stop
        self.assertEqual(read(p, b).hit, T + 60)
        e = walk(
            p,
            p.partial,
            0.01,
            b[15:],
            {},
            "swing",
            owner="system",
            order="capped",
            hours=72,
            funding_guard=True,
            premise=p.partial,
            stage_rule="reserve",
            overlay="staged",
            not_before=T + 60,
        )
        self.assertEqual(e["exit_end"], T + 120)
        self.assertEqual(e["reason"], "stop")

    def test_gap_rejected(self):
        p, b = scenario()
        b[16, 1] = 103.8
        e = walk(
            p,
            p.partial,
            0.01,
            b[15:],
            {},
            "swing",
            owner="system",
            order="capped",
            hours=72,
            funding_guard=True,
            premise=p.partial,
            stage_rule="reserve",
            overlay="staged",
            not_before=T + 60,
        )
        self.assertIsNone(e)

    def test_objective_spent(self):
        p, b = scenario()
        b[15, 2] = p.partial
        self.assertEqual(read(p, b).reason, "spent")

    def test_last_bar(self):
        p, b = scenario()
        b[-1, 1:] = b[15, 1:]
        b[15:18, 1:] = b[0, 1:]
        self.assertEqual(read(p, b).reason, "too_late")
        self.assertEqual(read(p, b, "follow").reason, "expired")

    def test_stale_capacity(self):
        p, b = scenario()
        b[14, 5] = b[15, 5] = 125
        self.assertEqual(read(p, b).reason, "capacity")

    def test_invalid(self):
        p, b = scenario()
        for owner in ("manual", "unknown", "mixed", None):
            with self.assertRaises(ValueError):
                decide(p, "delay", b, owner=owner)
        for x in (b[:-1], b[::-1]):
            with self.assertRaises(ValueError):
                read(p, x)
        for j, v in [(2, 101), (3, -7), (5, -1), (1, np.nan), (0, T + 60)]:
            c = b.copy()
            c[15, j] = v
            with self.assertRaises(ValueError):
                read(p, c)

    def test_no_future(self):
        p, b = scenario()
        gate = Gate(p, "confirm", b[:15], owner="system")
        self.assertIsNone(gate.consume(b[15]))
        self.assertEqual(gate.arm, T + 60)
        a = gate.consume(b[16])
        b[17:, 1:] = np.nan
        self.assertEqual(a, read(p, b))
        with self.assertRaises(ValueError):
            gate.consume(b[17])

    def test_locked_after_adverse(self):
        p, b = scenario()
        b[15, 1:5] = [102, 102, p.stop, 100]
        d = ProbeDelay([], None)
        d.windows[p.key] = b
        self.assertFalse(d.crossed(p, T))
        self.assertTrue(d.crossed(p, T + 60))
        z = Pending("trigger", T + 120, 100, 0, T + 60, T)
        self.assertEqual(lock_clock({p.key: z})[p.key].hit, T)

    def test_generated_paths(self):
        rng = np.random.default_rng(823)
        for i in range(180):
            p, b = scenario((-1) ** i)
            for row in b[15:]:
                l, h = sorted(rng.uniform(97, 110, 2))
                row[1:5] = [l, h, l, rng.uniform(l, h)]
                if i % 2:
                    row[1:5] = 200 - row[[1, 3, 2, 4]]
                row[5] = rng.choice([0, 100, 2000, 3000])
            for m in BASE:
                r = read(p, b, m)
                self.assertEqual((r.probe, r.arm, r.hit, r.reason), clocks(p, b, m)[:4])


class NetGuardTests(unittest.TestCase):
    def test_full_exposure(self):
        for d in (-1, 1):
            for mode in ("flat", "trail"):
                g = NetGuard(mode, d, 100, 0.01)
                old = 100 - d * 5
                new = g.observe(T, 100 + d * 0.1, 100, 0, 100, 0, 0, 1, old)
                self.assertEqual(new, old)
                stop = g.observe(T + 60, 100 + d * 2, 100, 0, 100, 0.02, 0.01, 1, old)
                target = g.floor
                self.assertGreaterEqual(
                    d * (stop - 100) - 0.0019 * (stop + 100) - 0.03 - 0.05,
                    target - 1e-10,
                )
                self.assertEqual(
                    g.observe(T + 120, 100, 100, 0, 100, 0.02, 0.01, 1, stop), stop
                )
                self.assertEqual(g.armed, T + 60)

    def test_partial(self):
        g = NetGuard("flat", 1, 100, 0.01)
        self.assertEqual(g.observe(T, 101, 100, -0.5, 149.5, 0, 0, 0.5, 98), 98)
        px = g.observe(T + 60, 104, 100, -0.5, 149.5, 0, 0, 0.5, 98)
        self.assertGreaterEqual(
            -0.5 + 0.5 * (px - 100) - 0.0019 * (149.5 + 0.5 * px) - 0.025, 0
        )
        with self.assertRaises(ValueError):
            g.observe(T + 120, 104, 100, 0, 100, 0, 0, 1, px)

    def test_credit_not_spent(self):
        def price(paid):
            return NetGuard("trail", 1, 100, 0.01).observe(
                T, 103, 100, 0, 100, paid, 0, 1, 98
            )

        self.assertEqual(price(0), price(-1))
        self.assertGreater(price(0.1), price(0))

    def test_bad_configuration(self):
        with self.assertRaises(ValueError):
            NetGuard("trial", 1, 100, 0.01)
        with self.assertRaises(ValueError):
            NetGuard("trail", 1, 100, 0.01).observe(
                T, 103, 100, 0, 100, 0, 0, 1, float("nan")
            )
