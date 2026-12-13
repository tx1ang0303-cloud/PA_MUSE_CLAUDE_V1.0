"""Intrabar hypotheses from completed hourly prefixes, without conditioning on the 4h close."""

import hashlib
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from channel82_clock import Anchored, check_expiry
from channel82_signal import tag
from channel82_wait import Waiting
from follow73_data import Breakout
from prepare import aggregate
from trend70_signals import snap
from value75_signals import build, legs
from verify_minute import require
from wave71_book import run
from wave71_rank import FOUR, daily, midnight

HOUR = 3600
BAR = 900
ARMS = ("guard", "clock", "raw", "burst", "follow", "tight", "launch", "blend")


def check():
    check_expiry()
    p = Path(__file__).with_name("early83_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "7ab279ac4891459c2ada3019e31f2c00ddfdd72a8026fa2c8d9d27c617838361"
    )


@dataclass(frozen=True)
class Plan(Breakout):
    pushes: int
    hours: int
    first_stop: float
    near: float
    burst: bool
    follow: bool
    flag: bool

    @property
    def early(self):
        return self.hours < 4

    def valid(self, arm):
        require(arm in ARMS)
        if not self.early:
            return True
        if arm == "blend":
            return self.follow
        if arm == "launch":
            return self.follow and self.pushes < 2
        if self.pushes < 2:
            return False
        return (
            arm == "raw"
            or (arm == "burst" and self.burst)
            or (arm in ("follow", "tight") and self.follow)
        )


def convert(p, flag):
    return Plan(
        **{f.name: getattr(p, f.name) for f in fields(Breakout)},
        pushes=p.pushes,
        hours=4,
        first_stop=p.stop,
        near=p.stop,
        burst=False,
        follow=False,
        flag=flag,
    )


def decide(s, spec, prior, emas, elapsed, hours, raw, eligible):
    """The last rows in each argument MUST predate this decision."""
    dtime = int(raw[-1, 0]) + BAR
    dt = midnight(dtime)
    info = eligible.get((s, dt))
    if not info:
        return None
    mom, rank, liq, n = info
    if rank > n // 4 or min(raw[-4:, 5]) <= 0:
        return None
    d = 1 if mom > 0 else -1
    up, dn = (2, 3) if d > 0 else (3, 2)
    end = hours[-1]
    c = end[4]
    h = d * prior[-18:, up]
    level = max(h)
    if d * c <= level or d * (c - end[1]) <= 0:
        return None
    require(
        1 <= elapsed <= 3 and len(raw) == 4 * elapsed and int(raw[0, 0]) % FOUR == 0
    )
    now = aggregate(raw.reshape(1, -1, 6))[0]
    if d * (c - now[1]) <= 0:
        return None
    ratio = (c - now[dn]) / (now[up] - now[dn])
    if ratio < 0.5 or d * ((19 * emas[-1] + 2 * c) / 21 - emas[-6]) <= 0:
        return None
    tick = float(spec["tickSz"])
    entry = round(snap(now[up], tick, d) + d * tick, 12)
    bottom = min(d * now[dn], min(d * prior[-2:, dn]))
    stop = round(snap(d * bottom, tick, -d) - d * tick, 12)
    if min(entry, stop) <= 0 or d * (entry - stop) < 0.012 * entry:
        return None
    pushes = legs(h, d * prior[-18:, dn])
    before = hours[-13:-1]
    body = d * (c - end[1])
    burst = bool(
        min(before[:, 5]) > 0
        and body >= 0.5 * (end[2] - end[3])
        and body > np.median(np.abs(before[:, 4] - before[:, 1]))
        and (c - end[dn]) / (end[up] - end[dn]) >= 0.75
    )
    follow = bool(burst and d * c > d * raw[-2, 4] > level)
    low3 = min(d * hours[-3:, dn])
    near = min(
        d * snap(d * low3, tick, -d) - tick, d * snap(entry * (1 - d * 0.012), tick, -d)
    )
    near = round(d * max(d * stop, near), 12)
    require(d * (near - stop) >= 0 and d * (entry - near) >= 0.012 * entry - 1e-10)
    score = round((n - rank) / (n - 1) + abs(mom) + ratio, 10)
    return Plan(
        s,
        spec["market"],
        d,
        "H",
        rank,
        dt,
        dtime,
        entry,
        stop,
        score,
        mom,
        liq,
        n,
        d * level,
        pushes,
        elapsed,
        stop,
        near,
        burst,
        follow,
        False,
    )


def opportunities(s, spec, a, eligible, lo, hi):
    for chunk in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != BAR) + 1):
        start = np.flatnonzero(chunk[:, 0] % FOUR == 0)
        if not len(start):
            continue
        x = chunk[start[0] :]
        n = len(x) // 16
        if n < 120:
            continue
        full = aggregate(x[: n * 16].reshape(-1, 16, 6))
        hour = aggregate(x[: len(x) // 4 * 4].reshape(-1, 4, 6))
        ema = pd.Series(full[:, 4]).ewm(span=20, adjust=False).mean().to_numpy()
        for i in range(120, n + 1):
            k = 4 * i
            if k >= len(hour):
                break
            t = int(hour[k, 0])
            info = eligible.get((s, midnight(t)))
            if not info or info[1] > info[3] // 4:
                continue
            for j in range(1, 4):
                if k + j > len(hour) or not lo <= t + j * HOUR < hi:
                    continue
                p = decide(
                    s,
                    spec,
                    full[:i],
                    ema[:i],
                    j,
                    hour[: k + j],
                    x[4 * k : 4 * (k + j)],
                    eligible,
                )
                if p:
                    yield p


def generate(data, specs, ranks, lo, hi, original=None):
    if original is None:
        original = build(data, specs, ranks, lo, hi)
    base = [p for p in original if p.pushes >= 2 and lo <= p.t < hi]
    flags = tag(base, data)
    plans = [convert(p, not flags[p.s, p.t].admit("protect")) for p in base]
    eligible = daily(data, specs, ranks)
    for s, (a, _) in data.items():
        plans.extend(opportunities(s, specs[s], a, eligible, lo, hi))
    require(len({(p.s, p.t) for p in plans}) == len(plans))
    return sorted(plans, key=lambda p: (p.t, -p.score, p.s))


def choose(plans, arm):
    selected = []
    seen = set()
    for p in plans:
        k = (p.s, p.drive)
        if k in seen or not p.valid(arm):
            continue
        seen.add(k)
        if p.early and arm == "tight":
            p = replace(p, stop=p.near)
        selected.append(p)
    return selected


class Position(Anchored):
    def step(self, t, r, rate, last=False):
        expiry = self.p.t + 2 * FOUR
        require(self.start or t < expiry)
        super().step(t, r, rate, last)
        # Book.expire handles the regular four-hour timestamps. Offsets end
        # between those checks, before any new order decision on the next bar.
        if (
            self.p.t % FOUR
            and not (self.tag or self.start)
            and t + self.rule.bar >= expiry
        ):
            self.tag = "expiry"


def simulate(plans, data, specs, rates, arm, lo, hi, kw):
    flags = frozenset((p.s, p.t) for p in plans if p.flag)
    rule = Waiting(route="guard" if arm == "guard" else "either", flags=flags, **kw)
    return run(plans, data, specs, rates, rule, lo, hi, trade_type=Position)
