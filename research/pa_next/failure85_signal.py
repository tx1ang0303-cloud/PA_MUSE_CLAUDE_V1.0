"""Closed-quarter-hour failed breakout events and separate execution books."""

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from channel82_clock import Anchored, check_expiry
from channel82_signal import tag
from channel82_wait import Waiting
from early83_signal import Plan, convert
from trend70_signals import snap
from value75_signals import build
from verify_minute import require
from wave71_book import run
from wave71_rank import midnight

Q = 900
REVERSE = {"fade": "inside", "reject": "exit", "break": "confirm"}
DEFENSE = ("inside", "half", "exit", "confirm", "wait")
ARMS = ("guard", "clock", *DEFENSE, *REVERSE)


def check():
    check_expiry()
    text = Path(__file__).with_name("failure85_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(text.encode()).hexdigest()
        == "24ad575b234474b57c8b09362707c990ae1a1be320242c020688d9d3112f358e"
    )


@dataclass(frozen=True)
class Signal(Plan):
    origin: int
    source: str

    @property
    def ttl(self):
        return 8 * 3600 if self.source == "parent" else 3600


@dataclass(frozen=True)
class Event:
    s: str
    origin: int
    kind: str
    start: int
    inside: int
    retest: int
    t: int
    extreme: float
    low: float
    closing: float


def watch(p, a):
    d = p.side
    level = d * p.level
    entry = d * p.entry
    stop = d * p.stop
    up, dn = (2, 3) if d > 0 else (3, 2)
    i = a[:, 0].searchsorted(p.t)
    triggered = back = failed = 0
    done = set()
    for n, r in enumerate(a[i : i + 64]):
        t = p.t + n * Q
        if r[0] != t:
            return
        if not triggered and n >= 32:
            return
        if triggered and t > triggered + 32 * Q:
            return
        if r[5] <= 0:
            if triggered:
                return
            continue
        high, low, o, c = (d * r[k] for k in (up, dn, 1, 4))
        if low <= stop:
            return
        if not triggered:
            if high < entry:
                continue
            if o - entry > p.entry * 0.0005 + 1e-12:
                return
            triggered = t
            fill = max(o, entry)
            target = 2 * fill - stop
            if high >= target:
                return
            extreme = high
            continue
        if high >= target:
            return
        extreme = max(high, extreme)
        if c >= level:
            back = failed = 0
            continue
        end = t + Q
        if not back:
            back = end
            floor = low
            kind = "inside"
        elif not failed and high >= level:
            failed = end
            kind = "exit"
        elif failed and c < floor and c < o:
            kind = "confirm"
        else:
            floor = min(floor, low)
            continue
        floor = min(floor, low)
        if kind not in done:
            done.add(kind)
            yield Event(
                p.s,
                p.t,
                kind,
                triggered,
                back,
                failed,
                end,
                d * extreme,
                d * low,
                d * c,
            )
        if kind == "confirm":
            return


def opposite(p, z, tick):
    d = -p.side
    entry = round(snap(z.low, tick, d) + d * tick, 12)
    initial = round(snap(z.extreme, tick, -d) - d * tick, 12)
    stop = d * min(d * initial, d * snap(entry * (1 - 0.012 * d), tick, -d))
    if min(entry, stop) <= 0:
        return None
    return Signal(
        p.s,
        p.m,
        d,
        "F",
        p.rank,
        midnight(z.t),
        z.t,
        entry,
        stop,
        p.score,
        p.momentum,
        p.liquidity,
        p.count,
        p.level,
        p.pushes,
        4,
        initial,
        stop,
        False,
        False,
        False,
        p.t,
        z.kind,
    )


@dataclass
class Setups:
    parents: list
    inverse: list
    events: list

    def choose(self, arm):
        require(arm in ARMS)
        if arm not in REVERSE:
            return self.parents
        first = {}
        for p in self.inverse:
            if p.source == REVERSE[arm]:
                first.setdefault((p.s, p.drive), p)
        return list(first.values())

    def triggers(self, arm):
        event = "exit" if arm in ("wait", "half") else arm
        return {(z.s, z.origin, z.t): z for z in self.events if z.kind == event}

    def between(self, lo, hi):
        def part(rows):
            return [p for p in rows if lo <= p.t < hi]

        return Setups(part(self.parents), part(self.inverse), part(self.events))


def generate(data, specs, ranks, lo, hi):
    base = [
        p for p in build(data, specs, ranks, lo, hi) if p.pushes >= 2 and lo <= p.t < hi
    ]
    flags = tag(base, data)
    parents = [
        Signal(
            **asdict(convert(p, not flags[p.s, p.t].admit("protect"))),
            origin=p.t,
            source="parent",
        )
        for p in base
    ]
    inverse = []
    events = []
    for p in parents:
        for z in watch(p, data[p.s][0]):
            if z.t >= hi:
                break
            events.append(z)
            q = opposite(p, z, float(specs[p.s]["tickSz"]))
            if q:
                inverse.append(q)
    return Setups(parents, sorted(inverse, key=lambda q: (q.t, q.origin, q.s)), events)


@dataclass(frozen=True)
class Handling(Waiting):
    variant: str = "clock"
    alerts: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        super().__post_init__()
        require(self.variant in ARMS)


class Position(Anchored):
    def __init__(self, p, rule, tick, sizing):
        super().__init__(p, rule, tick, sizing)
        self.alert = self.intervene = 0
        self.edge = 0.0
        self.where = ""

    def reduce(self, t, x, reason):
        if self.intervene and self.rule.variant == "half" and reason == "defense":
            x *= 1 - self.d * self.rule.slip / 10000
        super().reduce(t, x, reason)

    def step(self, t, r, rate, last=False):
        v = self.rule.variant
        real = r is not None and r[5] > 0
        if self.intervene and self.due and real and self.d * (r[1] - self.stop) <= 0:
            self.due = 0
        require(self.start or t < self.p.t + self.p.ttl)
        super().step(t, r, rate, last)
        end = t + self.rule.bar
        if self.tag:
            return
        if not self.start:
            if self.p.source != "parent" and end >= self.p.t + self.p.ttl:
                self.tag = "expiry"
            return
        if v not in DEFENSE or end % Q or self.intervene:
            return
        if self.trim or self.be or self.tp or self.active or self.cut or self.due:
            return
        if self.alert:
            if not real:
                return
            if self.d * (r[4] - self.p.level) >= 0:
                self.where = "recovered"
            elif self.d * (r[4] - self.edge) < 0:
                self.where = "broke"
            elif end >= self.alert + 4 * Q:
                self.where = "timeout"
            else:
                return
        else:
            alert = self.rule.alerts.get((self.p.s, self.p.t, end))
            if not alert or self.start >= alert.inside - Q or self.mark >= 0:
                return
            self.alert = end
            self.edge = alert.low
            if v == "wait":
                return
            self.where = alert.kind
        self.intervene = end
        if v == "half":
            self.cut = True
        else:
            self.due = end

    def ledger(self):
        return dict(
            **super().ledger(),
            alert=self.alert,
            intervene=self.intervene,
            edge=self.edge,
            why=self.where,
            anchor=0,
        )


def simulate(ps, alerts, data, specs, rates, arm, lo, hi, kw):
    flags = frozenset((p.s, p.t) for p in ps if p.flag)
    rule = Handling(
        route="guard" if arm == "guard" else "either",
        flags=flags,
        variant=arm,
        alerts=alerts,
        **kw,
    )
    return run(ps, data, specs, rates, rule, lo, hi, trade_type=Position)
