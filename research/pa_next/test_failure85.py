import unittest
from dataclasses import asdict, replace

import numpy as np

from failure85_focus import Filtered, Timed, admit, validate
from failure85_signal import (
    Handling,
    Position,
    Q,
    Setups,
    Signal,
    check,
    opposite,
    simulate,
    watch,
)
from failure85_verify import inspect, reversal
from test_early83 import SPEC, plan
from trend70_data import START
from wave71_rank import FOUR


def parent(d=1, t=START):
    return Signal(
        **asdict(
            replace(
                plan(d),
                t=t,
                entry=110 if d == 1 else 90,
                level=108 if d == 1 else 92,
                stop=90 if d == 1 else 110,
                hours=4,
            )
        ),
        origin=t,
        source="parent",
    )


def tape(p, raw=None):
    if raw is None:
        raw = [
            [109, 112, 109, 111],
            [111, 111, 106, 107],
            [107, 109, 106.5, 107.5],
            [107.3, 107.8, 103, 104],
            [104, 106, 103, 105],
        ]
    a = np.array([[p.t + i * Q, *x, 1] for i, x in enumerate(raw)], dtype=float)
    if p.side < 0:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    return a


def ideas(p, a):
    alerts = list(watch(p, a))
    return Setups([p], [opposite(p, z, 0.01) for z in alerts], alerts)


class CausalEvents(unittest.TestCase):
    def test_prefix(self):
        check()
        validate()
        for d in (1, -1):
            p = parent(d)
            a = tape(p)
            book = ideas(p, a)
            self.assertEqual(
                [z.kind for z in book.events], ["inside", "exit", "confirm"]
            )
            for i, (z, q) in enumerate(zip(book.events, book.inverse, strict=True)):
                self.assertEqual(z.t, p.t + (2 + i) * Q)
                self.assertEqual(q.side, -d)
                self.assertEqual(list(watch(p, a[: i + 2])), book.events[: i + 1])
                inspect(p, z, a)
                reversal(q, z, p, 0.01)
                self.assertAlmostEqual(q.stop, 112.01 if d == 1 else 87.99)
            self.assertAlmostEqual(
                book.choose("break")[0].entry, 102.99 if d == 1 else 97.01
            )
            a[-1, 1:5] = [100, 200, 10, 100]
            self.assertEqual(list(watch(p, a)), book.events)

    def test_exclude_touch_interval(self):
        p = parent()
        a = tape(p)
        a[0, 3:5] = [102, 105]
        self.assertFalse(list(watch(p, a[:1])))
        self.assertEqual(next(iter(watch(p, a))).t, p.t + 2 * Q)

    def test_deadline_and_missing(self):
        p = parent()
        a = tape(p)
        a[2, 5] = 0
        self.assertEqual(len(list(watch(p, a))), 1)
        self.assertEqual(len(list(watch(p, np.delete(a, 2, axis=0)))), 1)
        lead = [109, 109, 105, 109]
        for k in (31, 32):
            a = tape(p, [lead] * k + [[109, 112, 109, 111], [111, 111, 106, 107]])
            self.assertEqual(len(list(watch(p, a))), int(k == 31))
            a = tape(p, [[109, 112, 109, 111]] + [lead] * k + [[109, 109, 106, 107]])
            self.assertEqual(len(list(watch(p, a))), int(k == 31))

    def test_recovery_resets(self):
        p = parent()
        a = tape(
            p,
            [
                [109, 112, 109, 111],
                [111, 111, 106, 107],
                [107, 109, 106, 108],
                [108, 109, 106, 107],
                [107, 109, 106, 107],
                [107, 107, 103, 104],
            ],
        )
        first, retest, confirm = list(watch(p, a))
        self.assertEqual(first.inside, p.t + 2 * Q)
        self.assertEqual(retest.inside, p.t + 4 * Q)
        self.assertEqual(confirm.retest, p.t + 5 * Q)

    def test_no_chase_or_after_one_r(self):
        for i, k, v in [
            (0, 1, 110.07),
            (0, 3, 90),
            (0, 2, 130),
            (1, 2, 130),
            (1, 3, 90),
        ]:
            a = tape(parent())
            a[i, k] = v
            self.assertFalse(list(watch(parent(), a)))

    def test_retest_cannot_confirm_itself(self):
        a = tape(parent())
        a[2, 3:5] = [103, 104]
        self.assertEqual(len(list(watch(parent(), a))), 2)

    def test_reverse_expiry(self):
        p = parent()
        q = ideas(p, tape(p)).choose("break")[0]
        for delay in (0, 900):
            for hit in (0, 3, 4):
                a = np.array(
                    [
                        [q.t + i * Q, 105, 106, 102 if i == hit else 104, 105, 1]
                        for i in range(6)
                    ],
                    float,
                )
                b = simulate(
                    [q],
                    {},
                    {q.s: (a, [])},
                    {q.s: SPEC},
                    {q.s: {}},
                    "break",
                    q.t,
                    q.t + 6 * Q,
                    {"delay": delay},
                )
                self.assertEqual(bool(b.trades), hit < 4 and hit * Q >= delay)
                if hit == 4:
                    self.assertEqual(b.log[-1]["t"], q.t + 4 * Q)


def position(p, a, arm, step=Q, slip=5):
    ps = ideas(p, a)
    return Position(
        p,
        Handling(
            variant=arm, route="either", alerts=ps.triggers(arm), slip=slip, bar=step
        ),
        0.01,
        (100, 0.1, 1.0, 11),
    )


def advance(h, a):
    for r in a:
        h.step(int(r[0]), r, 0)


class Decisions(unittest.TestCase):
    def test_next_open(self):
        for d in (1, -1):
            p = parent(d)
            a = tape(p)
            for n, arm in [(2, "inside"), (3, "half"), (3, "exit"), (4, "confirm")]:
                h = position(p, a, arm)
                advance(h, a[:n])
                self.assertEqual(h.intervene, p.t + n * Q)
                self.assertFalse(h.trim or h.tag)
                advance(h, a[n : n + 1])
                expected = a[n, 1] * (1 - d * 0.0005)
                if arm == "half":
                    self.assertAlmostEqual(h.partial, expected)
                    self.assertAlmostEqual(h.q, h.u / 2)
                    self.assertFalse(h.tag)
                else:
                    self.assertEqual(h.tag, "crossed")
                    self.assertAlmostEqual(h.x, expected)

    def test_wait(self):
        for c, reason in [(109, "recovered"), (105, "broke"), (107, "timeout")]:
            p = parent()
            a = tape(p)
            a = tape(p, [list(r[1:5]) for r in a[:3]] + [[107, 109, 104, c]] * 5)
            h = position(p, a, "wait")
            advance(h, a[:3])
            self.assertTrue(h.alert)
            self.assertFalse(h.intervene)
            n = 7 if reason == "timeout" else 4
            advance(h, a[3:n])
            self.assertEqual(h.where, reason)
            self.assertFalse(h.tag)
            advance(h, a[n : n + 1])
            self.assertEqual(h.tag, "crossed")

    def test_gap_supersedes_next_open(self):
        for arm in ("half", "exit"):
            p = parent()
            a = tape(p)
            h = position(p, a, arm)
            a[3, 1:5] = [89, 94, 80, 93]
            advance(h, a[:4])
            self.assertEqual(h.tag, "gap_stop")
            self.assertFalse(h.trim)
            self.assertAlmostEqual(h.x, 89 * 0.9995)

    def test_empty_and_funding(self):
        p = parent()
        a = tape(p)
        h = position(p, a, "half")
        advance(h, a[:3])
        a[3, 5] = 0
        advance(h, a[3:4])
        self.assertFalse(h.part)
        h.step(int(a[4, 0]), a[4], 0.01)
        self.assertEqual(h.part, p.t + 5 * Q)
        self.assertAlmostEqual(h.carry, 0.01 * 107.5 * 0.1)

    def test_no_late_action_from_pre_entry_pattern(self):
        p = parent()
        a = tape(p)
        h = position(p, a, "exit")
        a[0, 1:5] = [109, 109.5, 108, 109]
        a[1, 1] = 109
        advance(h, a[:4])
        self.assertEqual(h.start, p.t + Q)
        self.assertFalse(h.alert or h.intervene)

    def test_timing(self):
        for seconds in [7200, 8100]:
            self.assertEqual(admit("elapsed", START, START + seconds), seconds == 7200)
            self.assertEqual(admit("late", START, START + seconds), seconds > 7200)
        self.assertFalse(admit("block", START + FOUR - Q, START + FOUR))
        self.assertTrue(admit("block", START, START + FOUR - Q))
        for variant in ("elapsed", "late", "block", "both"):
            p = parent()
            a = tape(p)
            h = Filtered(
                p,
                Timed(
                    route="either",
                    variant="half",
                    timing=variant,
                    alerts=ideas(p, a).triggers("half"),
                ),
                0.01,
                (100, 0.1, 1.0, 11),
            )
            advance(h, a[:4])
            self.assertEqual(bool(h.trim), variant != "late")
