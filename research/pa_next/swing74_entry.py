"""Look only at candles completed before each possible order. No exchange I/O."""

import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from follow73_data import Breakout
from follow73_trade import Follow
from trend70_signals import snap
from verify_minute import require
from wave71_rank import FOUR

ORIGINAL = ("ref", "signal", "pivot", "wait_wide", "wait")
ARMS = ORIGINAL + ("gate_wide", "gate")
BAR = 900


def check():
    h = Path(__file__).with_name("swing74_addendum.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(h.encode()).hexdigest()
        == "d06a3379789c7e9800530f6fd4f2210a7d478859c6a281a3df612bf8d9bf47ac"
    )
    p = Path(__file__).with_name("swing74_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "c0633c319ad45d15e188ff98960ffd5c61db23b75abe33e14c9fe12a140a9a4b"
    )


@dataclass(frozen=True)
class Setup(Breakout):
    origin: int
    first_entry: float
    first_stop: float
    anchor: int

    @property
    def identity(self):
        return self.s, self.origin, self.side


class Position(Follow):
    def step(self, t, r, rate, last=False):
        deadline = self.p.origin + 2 * FOUR
        require(self.start or t < deadline)
        super().step(t, r, rate, last)
        # Parent book expires regular orders at 4h boundaries. Delayed setups
        # get the same original boundary, before any new admissions there.
        if (
            not self.start
            and not self.tag
            and self.p.t != self.p.origin
            and t + self.rule.bar >= deadline
        ):
            self.tag = "expiry"


def beyond(x, tick, d):
    return round(snap(x, tick, d) + d * tick, 12)


def protect(p, raw, tick):
    d = p.side
    x = beyond(raw, tick, -d)
    limit = snap(p.entry * (1 - d * 0.012), tick, -d)
    s = min(d * x, d * limit) * d
    if s <= 0 or d * (s - p.first_stop) < -1e-10:
        return None
    return replace(p, stop=s)


def candle(r, d):
    return d * r[1], d * r[2 if d == 1 else 3], d * r[3 if d == 1 else 2], d * r[4]


def strong(r, level):
    o, h, l, c = r
    return c > o and c > level and 2 * c >= h + l


def pivot(c):
    for i in range(len(c) - 3, 1, -1):
        low = c[i][2]
        if not min(v[2] for v in c[:i]) < low < min(c[i - 1][2], c[i - 2][2]):
            continue
        if min(v[2] for v in c[i + 1 :]) <= low:
            continue
        if any(strong(r, max(v[1] for v in c[i - 2 : i + 1])) for r in c[i + 1 :]):
            return i
    return None


def pullback(p, a, tick, previous):
    d = p.side
    anchor = None
    extreme = None
    for j, r in enumerate(a[:16]):
        if r[0] != p.origin + j * BAR or r[5] <= 0:
            return None
        c = candle(r, d)
        if c[2] <= d * p.first_stop:
            return None
        if anchor is not None:
            if c[2] < extreme:
                anchor, extreme = int(r[0]), c[2]
            if strong(c, max(previous[1], d * p.level)):
                e = beyond(c[1] * d, tick, d)
                if d * (e - p.entry) > 1e-10 or e <= 0:
                    return None
                candidate = replace(p, entry=e, t=int(r[0]) + BAR, anchor=anchor)
                plan = protect(candidate, extreme * d, tick)
                if plan and plan.R <= p.R + 1e-10:
                    return plan
                return None
        elif c[2] < previous[2]:
            anchor, extreme = int(r[0]), min(previous[2], c[2])
        previous = c
    return None


def variants(q, a, tick):
    p = Setup(**asdict(q), origin=q.t, first_entry=q.entry, first_stop=q.stop, anchor=0)
    j = a[:, 0].searchsorted(p.t)
    prior = a[j - 16 : j]
    require(
        len(prior) == 16
        and np.array_equal(prior[:, 0], np.arange(p.t - FOUR, p.t, BAR))
    )
    c = [candle(r, p.side) for r in prior]
    k = int(np.argmin([r[2] for r in c]))
    s = protect(replace(p, anchor=int(prior[k, 0])), p.side * c[k][2], tick)
    out = {"ref": p, "signal": s or p, "pivot": p}
    if (prior[:, 5] > 0).all():
        i = pivot(c)
        if i is not None:
            out["pivot"] = (
                protect(replace(p, anchor=int(prior[i, 0])), p.side * c[i][2], tick)
                or p
            )
    if prior[-1, 5] > 0:
        late = pullback(p, a[j : j + 16], tick, c[-1])
        if late:
            out["wait"] = late
            out["wait_wide"] = replace(late, stop=p.stop)
            # Diagnostic only. No execution at any touch prior to confirmation.
            wide = replace(late, entry=p.entry, stop=p.stop)
            raw = a[j + (late.anchor - p.origin) // BAR, 3 if p.side == 1 else 2]
            out["gate_wide"] = wide
            out["gate"] = protect(wide, raw, tick) or wide
    return out


def plans(ps, data, specs):
    check()
    cases = {k: [] for k in ARMS}
    for p in ps:
        tick = float(specs[p.s]["tickSz"])
        for arm, r in variants(p, data[p.s][0], tick).items():
            require(
                r.origin <= r.t <= r.origin + FOUR
                and r.R >= 0.012 * r.entry - 1e-10
                and r.R <= p.R + 1e-10
            )
            require(
                r.side * (r.stop - p.stop) >= -1e-10
                and r.side * (r.entry - p.entry) <= 1e-10
            )
            cases[arm].append(r)
    return cases
