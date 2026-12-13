"""Closed-bar daily leadership and 4h pullbacks. No I/O outside the offline bundle."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import aggregate
from trend70_data import LAST, START
from trend70_signals import Signal, snap
from verify_minute import require

DIGEST = "77bcf204bdd72e671fac055a8118215f6b5f5e5a09aaaf05a68284970884996e"
FOUR = 14400
DAY = 86400


@dataclass(frozen=True)
class Idea(Signal):
    momentum: float
    liquidity: int
    count: int


def check():
    b = Path(__file__).with_name("wave71_protocol.txt").read_text(encoding="utf8")
    require(hashlib.sha256(b.encode()).hexdigest() == DIGEST)


def midnight(t):
    return (int(t) + 28800) // DAY * DAY - 28800


def blocks(a, period):
    for x in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
        first = np.flatnonzero((x[:, 0] + 28800) % period == 0)
        n = period // 900
        if not len(first):
            continue
        x = x[first[0] :]
        if len(x) >= n:
            yield aggregate(x[: len(x) // n * n].reshape(-1, n, 6))


def daily(data, specs, ranks):
    days = defaultdict(list)
    for s, (a, _) in data.items():
        for x in blocks(a, DAY):
            t, _, h, l, c, v = x.T
            tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
            for i in range(14, len(x)):
                dt = int(t[i] + DAY)
                liq = ranks.get((s, dt), 99)
                if liq > 24 or not np.all(v[i - 13 : i + 1] > 0):
                    continue
                length = tr[i - 14 : i].sum()
                if length <= 0:
                    continue
                ratio = (c[i] - c[i - 14]) / length
                sign = int(np.sign(ratio))
                earlier = slice(i - 5, i - 2)
                recent = slice(i - 2, i + 1)
                aligned = (
                    sign * (c[i] - c[i - 3]) > 0
                    and sign * (max(h[recent]) - max(h[earlier])) > 0
                    and sign * (min(l[recent]) - min(l[earlier])) > 0
                )
                days[dt, specs[s]["market"]].append((float(ratio), s, liq, aligned))
    eligible = {}
    for (dt, _), pool in days.items():
        n = len(pool)
        if n < 8:
            continue
        for k, (ratio, s, liq, ok) in enumerate(sorted(pool)):
            if not ok:
                continue
            rank = n - k if ratio > 0 else k + 1
            eligible[s, dt] = (ratio, rank, liq, n)
    return eligible


def proposals(s, x, a, eligible, lo=START, hi=LAST, peers=False):
    tick = float(x["tickSz"])
    seen = set()
    for h in blocks(a, FOUR):
        if len(h) <= 120:
            continue
        ema = pd.Series(h[:, 4]).ewm(span=20, adjust=False).mean().to_numpy()
        for i in range(120, len(h)):
            r = h[i]
            t = int(r[0] + FOUR)
            dt = midnight(t)
            k = eligible.get((s, dt))
            if not k or r[5] <= 0 or t < lo or t >= hi:
                continue
            mom, rank, liq, n = k
            d = 1 if mom > 0 else -1
            up, dn = (2, 3) if d == 1 else (3, 2)
            if d * (r[4] - r[1]) <= 0 or d * (ema[i] - ema[i - 6]) <= 0:
                continue
            location = (r[4] - r[dn]) / (r[up] - r[dn])
            if location < 0.5:
                continue
            leader = rank <= n // 4
            kinds = []
            if (
                d * (h[i - 1, 4] - ema[i - 1]) > 0
                and d * (r[dn] - ema[i]) <= 0
                and d * (r[4] - ema[i]) >= 0
            ):
                kinds.append("P" if leader else "M")
            if (leader or peers) and d * r[4] > max(d * h[i - 18 : i, up]):
                kinds.append("B" if leader else "other")
            if not kinds:
                continue
            entry = round(snap(r[up], tick, d) + d * tick, 12)
            stop = round(
                snap(min(d * h[i - 2 : i + 1, dn]) * d, tick, -d) - d * tick, 12
            )
            if min(entry, stop) <= 0 or d * (entry - stop) < entry * 0.012:
                continue
            score = round((n - rank) / (n - 1) + abs(mom) + location, 10)
            for kind in kinds:
                if (dt, kind) in seen:
                    continue
                seen.add((dt, kind))
                yield Idea(
                    s,
                    x["market"],
                    d,
                    kind,
                    rank,
                    dt,
                    t,
                    entry,
                    stop,
                    score,
                    mom,
                    liq,
                    n,
                )


def screen(data, specs, ranks, lo=START, hi=LAST):
    check()
    eligible = daily(data, specs, ranks)
    return sorted(
        (
            p
            for s, (a, _) in data.items()
            for p in proposals(s, specs[s], a, eligible, lo, hi)
        ),
        key=lambda p: (p.t, -p.score, p.s, p.kind),
    )
