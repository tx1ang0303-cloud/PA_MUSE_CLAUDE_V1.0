"""PA87. Entry decisions recorded before fills; trailing stops after completed bars."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from failure85_signal import Handling, Position
from peers86_signal import check as previous
from trend70_signals import snap
from verify_minute import require
from wave71_book import Book, run

STAGES = ("first", "tail", "swing", "hour", "wick")
ARMS = ("guard", "clock", "veto", "busy", "queue", "permit", *STAGES, "gated")
WITH_VETO = frozenset(("veto", "busy", "queue", "permit"))


def check():
    previous()
    p = Path(__file__).with_name("swing87_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "029e3e2d9d44a12510b898687a2ac8bb855bccc4facd4216b1a9c37c405cb0bc"
    )


@dataclass(frozen=True)
class Rules(Handling):
    stage: str = "clock"

    def __post_init__(self):
        super().__post_init__()
        require(self.stage in ARMS)


def policy(arm, ps, opts):
    return Rules(
        stage=arm,
        variant="guard" if arm == "guard" else "clock",
        route="guard" if arm == "guard" else "either",
        flags=frozenset((p.s, p.t) for p in ps if p.flag),
        **opts,
    )


def allowed(kind, verdict):
    if kind == "busy":
        return verdict != "held"
    if kind == "queue":
        return verdict not in ("full", "priority")
    if kind in ("permit", "gated"):
        return verdict == "pending"
    require(kind in ARMS)
    return True


class Journal(Book):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decisions = {}

    def admit(self, p):
        i = p.s, p.t
        require(i not in self.decisions)
        held = self.live.get(p.s)
        count = len(self.live)
        open_count = sum(bool(z.start) for z in self.live.values())
        same = held.p.t if held else 0
        floor = min(
            (z.p.score for z in self.live.values() if not z.start), default=None
        )
        previous = self.reasons.copy()
        super().admit(p)
        if self.live.get(p.s) and self.live[p.s].p is p:
            result = "pending"
        else:
            events = list((self.reasons - previous).elements())
            require(len(events) == 1)
            result = events[0]
        self.decisions[i] = {
            "s": p.s,
            "t": p.t,
            "at": p.t + self.rule.delay,
            "score": p.score,
            "slots_before": count,
            "opened": open_count,
            "same": same,
            "lowest": floor if floor is not None else "",
            "verdict": result,
        }


def select(ps, arm, clock):
    if arm not in ("busy", "queue", "permit", "gated"):
        return ps
    return [
        p
        for p in ps
        if allowed(arm, clock.decisions.get((p.s, p.t), {}).get("verdict", "delayed"))
    ]


class Pivot:
    def __init__(self, wick=False):
        self.wick = wick
        self.record = None
        self.minimum = None
        self.previous = None
        self.pull = False

    def update(self, t, high, low, close):
        result = None
        if self.record is None or high > self.record[0]:
            if self.pull and (self.wick or close > self.record[0]):
                result = (self.record[1], self.minimum[1], self.minimum[0])
            self.record = (high, t)
            self.pull = False
            self.minimum = None
        else:
            if low < self.previous:
                self.pull = True
            if self.minimum is None or low < self.minimum[0]:
                self.minimum = (low, t)
        self.previous = low
        return result


class Swing(Position):
    def __init__(self, *args):
        super().__init__(*args)
        stage = self.rule.stage
        self.width = 3600 if stage == "hour" else 900
        self.state = Pivot(stage == "wick")
        self.hh = self.ll = None
        self.n = 0
        self.moves = []

    def signal(self, end, r):
        step = self.rule.bar
        t = end - step
        if t % self.width == 0:
            self.n = 0
            self.hh = self.ll = None
        real = r is not None and r[5] > 0
        if r is not None:
            self.n += 1
        d = self.d
        if real:
            h, l = d * r[2 if d > 0 else 3], d * r[3 if d > 0 else 2]
            self.hh = h if self.hh is None else max(self.hh, h)
            self.ll = l if self.ll is None else min(self.ll, l)
        if end % self.width:
            return None
        if not real or self.n * step != self.width or end - self.width <= self.start:
            self.state = Pivot(self.rule.stage == "wick")
            return None
        return self.state.update(end, self.hh, self.ll, d * r[4])

    def step(self, t, r, rate, last=False):
        old = self.stop
        super().step(t, r, rate, last)
        require(self.d * (self.stop - old) >= 0)
        if not self.start or self.tag:
            return
        end = t + self.rule.bar
        candidate = self.signal(end, r)
        if (
            candidate is None
            or not self.be
            or self.trim == "defense"
            or self.cut
            or self.due
        ):
            return
        if (self.rule.stage == "first" and self.tp) or (
            self.rule.stage == "tail" and not self.tp
        ):
            return
        high_at, low_at, level = candidate
        d = self.d
        target = snap(d * level - d * self.tick, self.tick, -d)
        if d * (target - self.stop) < self.tick * 0.999999 or not self.room(target):
            return
        planned = self.pnl(target * (1 - d * self.rule.slip / 10000))
        if planned <= 1e-9:
            return
        self.moves.append(
            [
                int(end),
                int(high_at),
                int(low_at),
                float(self.stop),
                float(target),
                float(planned),
                int(bool(self.tp)),
            ]
        )
        self.stop = target
        self.trail += 1

    def ledger(self):
        return dict(
            **super().ledger(), moves=json.dumps(self.moves, separators=(",", ":"))
        )


def execute(ps, arm, data, specs, rates, lo, hi, kw, reference=None):
    if arm in ("busy", "queue", "permit", "gated"):
        ps = select(ps, arm, reference)
    rule = policy(arm, ps, kw)
    kind = Swing if arm in (*STAGES, "gated") else Position
    b = run(ps, data, specs, rates, rule, lo, hi, trade_type=kind, book_type=Journal)
    for r in b.trades:
        r.setdefault("moves", "[]")
    return b


def split(u):
    open_set = u.parents
    veto = u.choose("veto")
    return {arm: veto if arm in WITH_VETO else open_set for arm in ARMS}


def booked(plans, data, specs, rates, lo, hi, kw):
    ref = None
    for arm in ARMS:
        b = execute(plans[arm], arm, data, specs, rates, lo, hi, kw, ref)
        if arm == "clock":
            ref = b
        yield arm, b
