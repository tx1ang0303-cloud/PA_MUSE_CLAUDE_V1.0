import unittest
from types import SimpleNamespace
import numpy as np
from follow_guard import NetGuard
from wave_guard import WaveTrail
from wave_study import decisive, select
from wave_verify import rederive


def push(w, row, old):
    o, h, l, c = row
    for _ in range(5):
        old = w.push(w.last + 60, o, h, l, c, old)
    return old


class WaveCheck(unittest.TestCase):
    def test_rise_confirm(self):
        for d in (1, -1):
            w = WaveTrail(d, 0.1, 240)
            old = 100 - 10 * d
            for o, h, l, c in [
                (100, 102, 99, 101),
                (101, 105, 100, 104),
                (104, 106, 98, 102),
                (102, 106, 101, 106),
            ]:
                row = (o, h, l, c) if d == 1 else (200 - o, 200 - l, 200 - h, 200 - c)
                self.assertEqual(push(w, row, old), old)
            self.assertEqual([x[1] for x in w.steps], [0, 1, 1, 1])
            self.assertEqual(w.raised, 0)
            self.assertEqual(w.skips, 1)
            final = push(w, (106, 108, 101, 107) if d == 1 else (94, 99, 92, 93), old)
            self.assertEqual(final, 97.9 if d == 1 else 102.1)
            self.assertEqual(w.raised, 1)

    def test_previous_stop_stands(self):
        w = WaveTrail(1, 0.1, 240)
        for row in [(100, 102, 99, 101), (101, 102, 98, 100), (100, 104, 99, 103)]:
            self.assertEqual(push(w, row, 99), 99)
        self.assertEqual(w.steps[-1][2], 97.9)

    def test_gap_and_partial(self):
        w = WaveTrail(1, 0.1, 300)
        for t in (360, 420, 480, 540, 600, 660, 780, 840):
            w.push(t, 100, 102, 99, 101, 97)
        self.assertFalse(w.steps)
        push(w, (100, 102, 99, 101), 97)
        self.assertFalse(w.strong)
        push(w, (101, 104, 100, 103), 97)
        self.assertTrue(w.strong)
        w.push(w.last + 120, 100, 102, 99, 101, 97)
        self.assertFalse(w.strong)
        self.assertIsNone(w.peak)

    def test_stall(self):
        for tail in [[103, 102], [104, 104, 104]]:
            w = WaveTrail(1, 0.1, 240)
            push(w, (100, 102, 99, 101), 90)
            push(w, (101, 105, 100, 104), 90)
            for c in tail:
                self.assertTrue(w.strong)
                push(w, (104, 105, 100, c), 90)
            self.assertFalse(w.strong)

    def test_bad_observation(self):
        for side in [True, 0, 1.25]:
            with self.assertRaises(ValueError):
                WaveTrail(side, 1, 60)
        w = WaveTrail(1, 0.1, 240)
        for t, c in [(300, 0), (300, float("nan")), (240, 100), (300, 102)]:
            with self.assertRaises(ValueError):
                w.push(t, 100, 101, 99, c, 95)
        self.assertFalse(w.steps)

    def test_peak_hold_is_not_floor_hold(self):
        g = NetGuard("bar", 1, 100, 0.01)

        def apply(t, c, old, paid=0, pause=True):
            return g.observe(t, c, 100, 0, 100, paid, 0, 1, old, pause_peak=pause)

        self.assertEqual(apply(900, 110, 95), 95)
        self.assertFalse(g.armed)
        s = apply(1800, 104, 95, pause=False)
        self.assertGreater(s, 100)
        floor = g.floor
        x = apply(2700, 120, s, 0.5)
        self.assertGreater(x, s)
        self.assertEqual(g.floor, floor)
        self.assertEqual(apply(3600, 101, x, 0, False), x)
        self.assertEqual(g.floor, floor)

    def test_signal(self):
        for d in (1, -1):
            p = SimpleNamespace(side=d, end=3600)
            a = np.array(
                [[t, 100, 101, 99, 100, 1] for t in range(1800, p.end, 60)], dtype=float
            )
            a[-1, 2:5] = (103, 99, 102) if d > 0 else (101, 97, 98)
            self.assertTrue(decisive(p, a))
            a[-1, 4] -= 0.01 * d
            self.assertFalse(decisive(p, a))
            a[-1, 4] = 100 + 3 * d
            a[0, 5] = 0
            self.assertFalse(decisive(p, a))

    def test_selection_groups(self):
        plans = {i: SimpleNamespace(key=i, end=i, symbol="A") for i in range(4)}
        table = {
            i: dict(
                wide=str(int(i != 3)),
                family="single" if i == 0 else "double",
                decisive=int(i == 1),
            )
            for i in plans
        }
        db = SimpleNamespace(
            plans=plans,
            table=table,
            pending={},
            series={i: "late" for i in plans},
            events={"adaptive": {}},
        )
        for rule, keys in [
            ("single", [0]),
            ("adaptive", [1, 2]),
            ("narrow", [1, 2, 3]),
            ("decisive", [1]),
        ]:
            self.assertEqual([p.key for p in select(db, "all", rule).seq], keys)

    def test_exit_minute_ineligible(self):
        e = dict(
            side=1,
            entry_time=240,
            exit_end=600,
            wave_steps=[],
            initial_stop=91,
            wave_raised=0,
            wave_strong=0,
        )
        a = np.array(
            [[t, 100, 101, 98, 100, 1] for t in range(240, 601, 60)], dtype=float
        )
        self.assertEqual(rederive(e, a, 0.1), set())
        e["exit_end"] = 660
        with self.assertRaises(ValueError):
            rederive(e, a, 0.1)
        a[2, 5] = 0
        self.assertEqual(rederive(e, a, 0.1), set())
