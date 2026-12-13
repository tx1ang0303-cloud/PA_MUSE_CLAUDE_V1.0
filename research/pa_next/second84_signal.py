"""Independent hourly leg counts, evaluated before the attempted continuation."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from channel82_clock import Anchored
from channel82_signal import tag
from channel82_wait import Waiting
from early83_signal import Plan, convert
from early83_signal import check as prior
from prepare import aggregate
from trend70_signals import snap
from value75_signals import build, reward
from verify_minute import require
from wave71_book import run
from wave71_rank import FOUR, daily, midnight

HOUR = 3600
ARMS = ("guard", "clock", "first", "second", "turn", "space", "quality", "join")


def check():
    prior()
    x = Path(__file__).with_name("second84_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(x.encode()).hexdigest()
        == "175903687b04abf8c231343f0c3880af0dc9b63030cc5ef3d7ab4e946db27eca"
    )


@dataclass(frozen=True)
class Count(Plan):
    attempt: int = 0
    pole_time: int = 0
    recovery: int = 0
    room: float = 0
    turn: bool = False
    premise: float = 0

    def valid(self, arm):
        require(arm in ARMS)
        if not self.attempt:
            return arm in ("guard", "clock", "join")
        if self.attempt == 1:
            return arm == "first"
        if arm == "turn":
            return self.turn
        if arm == "space":
            return self.room >= 1
        if arm in ("quality", "join"):
            return self.turn and self.room >= 1
        return arm == "second"

    @property
    def ttl(self):
        return HOUR if self.attempt else 2 * FOUR


def count(high, low):
    legs = 0
    recovery = 0
    falling = False
    for i in range(1, len(high)):
        rise = high[i] > high[i - 1]
        fall = low[i] < low[i - 1]
        if rise and fall:
            return 0, 0
        if rise and falling:
            recovery = i
            falling = False
        if fall and not falling:
            legs += 1
            if legs > 2:
                return 0, 0
            falling = True
    return legs, recovery


def setup(s, x, h, ema, info):
    mom, rank, liq, n = info
    d = 1 if mom > 0 else -1
    if rank > n // 4 or d * (ema[-1] - ema[-7]) <= 0:
        return None
    up, dn = (2, 3) if d == 1 else (3, 2)
    if d * (h[-1, dn] - h[-2, dn]) >= 0 or d * (h[-1, up] - h[-2, up]) > 0:
        return None
    top = d * h[:, up]
    age = int(np.argmax(top[::-1]))
    if age < 1 or age > 12:
        return None
    high = top[-age - 1 :]
    low = d * h[-age - 1 :, dn]
    if high[0] <= d * ema[-1] or min(h[-age - 1 :, 5]) <= 0:
        return None
    attempt, b = count(high, low)
    if not attempt or high[-1] <= low[-1]:
        return None
    step = float(x["tickSz"])
    e = round(snap(h[-1, up], step, d) + d * step, 12)
    first = round(snap(d * min(low), step, -d) - d * step, 12)
    stop = d * min(d * first, d * snap(e * (1 - 0.012 * d), step, -d))
    if min(stop, e) <= 0 or d * e > high[0] + 1e-7 * step:
        return None
    require(d * (e - stop) >= 0.012 * e - 1e-9)
    location = (d * h[-1, 4] - low[-1]) / (high[-1] - low[-1])
    turn = bool(location >= 0.5 and d * (h[-1, 4] - h[-1, 1]) > 0)
    t = int(h[-1, 0]) + HOUR
    net, loss = reward(e, stop, d * high[0], d)
    require(loss > 0)
    return Count(
        s,
        x["market"],
        d,
        ("H" if d > 0 else "L") + str(attempt),
        rank,
        midnight(t),
        t,
        e,
        stop,
        round((n - rank) / (n - 1) + abs(mom) + location, 10),
        mom,
        liq,
        n,
        d * high[0],
        0,
        age,
        first,
        stop,
        False,
        False,
        False,
        attempt,
        int(h[-age - 1, 0]),
        int(h[b - age - 1, 0]) if b else 0,
        net / loss,
        turn,
        ema[-1],
    )


def opportunities(s, x, a, eligible, lo, hi):
    for chunk in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
        steps = np.flatnonzero(chunk[:, 0] % FOUR == 0)
        if not len(steps):
            continue
        z = chunk[steps[0] :]
        n = len(z) // 4
        if n < 480:
            continue
        h = aggregate(z[: 4 * n].reshape(-1, 4, 6))
        four = aggregate(z[: 16 * (n // 4)].reshape(-1, 16, 6))
        ema = pd.Series(four[:, 4]).ewm(span=20, adjust=False).mean().to_numpy()
        active = np.min(z[: 4 * n, 5].reshape(-1, 4), axis=1) > 0
        for j in range(480, n + 1):
            t = int(h[j - 1, 0]) + HOUR
            if t < lo or t >= hi or not active[j - 1]:
                continue
            info = eligible.get((s, midnight(t)))
            if not info:
                continue
            p = setup(s, x, h[j - 36 : j], ema[: j // 4], info)
            if p:
                yield p


def generate(data, specs, ranks, lo, hi):
    base = [
        p for p in build(data, specs, ranks, lo, hi) if p.pushes >= 2 and lo <= p.t < hi
    ]
    tags = tag(base, data)
    ideas = [
        Count(**asdict(convert(p, not tags[p.s, p.t].admit("protect")))) for p in base
    ]
    ranked = daily(data, specs, ranks)
    for s, (a, _) in data.items():
        ideas.extend(opportunities(s, specs[s], a, ranked, lo, hi))
    return sorted(ideas, key=lambda p: (p.t, bool(p.attempt), -p.score, p.s))


def choose(plans, arm):
    seen = set()
    rows = []
    for p in plans:
        i = p.s, p.drive
        if i in seen or not p.valid(arm):
            continue
        seen.add(i)
        rows.append(p)
    return rows


class Position(Anchored):
    def step(self, t, r, rate, last=False):
        deadline = self.p.t + self.p.ttl
        require(self.start or t < deadline)
        super().step(t, r, rate, last)
        if (
            not (self.start or self.tag)
            and self.p.attempt
            and t + self.rule.bar >= deadline
        ):
            self.tag = "expiry"


def simulate(plans, data, specs, rates, arm, lo, hi, kw):
    flags = frozenset((p.s, p.t) for p in plans if p.flag)
    rule = Waiting(route="guard" if arm == "guard" else "either", flags=flags, **kw)
    return run(plans, data, specs, rates, rule, lo, hi, trade_type=Position)
