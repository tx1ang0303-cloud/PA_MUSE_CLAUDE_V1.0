"""Causal 15-minute entry gates. All arms preserve the original order levels."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from retain76_trade import Policy, Retain
from retain76_trade import check as check_control
from value75_more import check as check_signal
from verify_minute import require
from wave71_rank import FOUR

BAR = 900
TTL = 2 * FOUR
ARMS = ("guard", "cancel", "first", "test", "second", "mix")
WITHDRAW = ("cancel", "mix")


def check():
    check_control()
    check_signal()
    p = Path(__file__).with_name("entry78_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "6242d031258c977746265572fc69665524f650099ff76b0cadbc480c88a9357e"
    )


@dataclass
class Sequence:
    level: float
    last: tuple | None = None
    broken: bool = False
    clean: bool = True
    count: int = 0
    pull: int = 0
    deep: bool = False
    anchor: int = 0
    last_deep: bool = False

    def update(self, t, candle):
        o, h, l, c = candle
        prev = self.last
        self.last = candle
        if not self.broken:
            self.broken = c > self.level
            return
        if c <= self.level:
            self.clean = False
        if self.pull:
            self.deep |= bool(l <= self.level)
            if c > max(prev[1], self.level, o) and c >= (h + l) / 2:
                self.last_deep = self.deep
                self.anchor = self.pull
                self.count += 1
                self.pull = 0
                self.deep = False
        elif l < prev[2] or l <= self.level:
            self.pull = t
            self.deep = bool(l <= self.level)

    @property
    def ready(self):
        return self.pull == 0 and self.count > 0


def signed(b, d):
    return d * b[1], d * b[2 if d == 1 else 3], d * b[3 if d == 1 else 2], d * b[4]


def assess(p, a):
    """Return the first activation *time*, never a predated decision."""
    require(p.t == p.origin)
    d = p.side
    line = d * p.level
    seq = Sequence(line)
    j = a[:, 0].searchsorted(p.origin)
    prior = a[j - 16 : j]
    require(len(prior) == 16)
    for i, b in enumerate(prior):
        t = p.origin - FOUR + i * BAR
        require(b[0] == t)
        if b[5] <= 0:
            seq = Sequence(line, clean=False)
        else:
            seq.update(t, signed(b, d))
    plans = {"guard": p, "cancel": p}
    if seq.clean and seq.broken:
        plans["mix"] = p
    meta = {
        "clean": int("mix" in plans),
        "initial": seq.count,
        "open_pull": int(bool(seq.pull)),
        "reason": "expiry",
    }

    def register(end):
        if not seq.ready:
            return
        q = replace(p, t=end, anchor=seq.anchor)
        for name in ("first", "mix"):
            plans.setdefault(name, q)
        if seq.last_deep:
            plans.setdefault("test", q)
        if seq.count >= 2:
            plans.setdefault("second", q)

    register(p.origin)
    for k in range(TTL // BAR - 1):
        if len(plans) == len(ARMS):
            meta["reason"] = "all"
            break
        t = p.origin + k * BAR
        if j + k >= len(a) or a[j + k, 0] != t or a[j + k, 5] <= 0:
            meta["reason"] = "inactive"
            break
        row = signed(a[j + k], d)
        if row[1] >= d * p.entry or row[2] <= d * p.stop:
            meta["reason"] = "crossed"
            break
        seq.update(t, row)
        register(t + BAR)
    return plans, meta


def prepare(ps, data):
    cases = {k: [] for k in ARMS}
    info = []
    for p in ps:
        plans, meta = assess(p, data[p.s][0])
        for name, q in plans.items():
            require(p.t <= q.t < p.t + TTL and q.entry == p.entry and q.stop == p.stop)
            cases[name].append(q)
        info.append(
            dict(
                s=p.s,
                origin=p.origin,
                market=p.m,
                side=p.side,
                pushes=p.pushes,
                entry=p.entry,
                stop=p.stop,
                level=p.level,
                **meta,
                **{k: plans[k].t if k in plans else 0 for k in ARMS},
            )
        )
    return cases, info


def resolve(plans, data, arm, delay, hi):
    """Same-time tie handling is local. A delayed plan cannot be admitted at expiry."""
    selected = {}
    for p in plans:
        if p.t + delay >= min(p.origin + TTL, hi):
            continue
        if delay and arm in WITHDRAW:
            a = data[p.s][0]
            i = a[:, 0].searchsorted(p.t)
            if (
                i < len(a)
                and a[i, 0] == p.t
                and a[i, 5] > 0
                and p.side * (a[i, 4] - p.level) < 0
            ):
                continue
        key = p.s, p.t
        other = selected.get(key)
        if not other or (p.score, -p.origin) > (other.score, -other.origin):
            selected[key] = p
    return list(selected.values())


@dataclass(frozen=True)
class Entry(Policy):
    policy: str = "guard"
    gate: str = "guard"

    def __post_init__(self):
        super().__post_init__()
        require(self.policy == "guard" and self.gate in ARMS)


class Position(Retain):
    def step(self, t, r, rate, last=False):
        deadline = self.p.origin + TTL
        require(self.start or t < deadline)
        super().step(t, r, rate, last)
        if self.start or self.tag:
            return
        end = t + self.rule.bar
        if t % BAR == 0:
            self.pending_close = None
        if r is not None and r[5] > 0:
            self.pending_close = r[4]
        if (
            self.rule.gate in WITHDRAW
            and end % BAR == 0
            and self.pending_close is not None
            and self.d * (self.pending_close - self.p.level) < 0
        ):
            self.tag = "withdraw"
        elif self.p.t != self.p.origin and end >= deadline:
            self.tag = "expiry"
