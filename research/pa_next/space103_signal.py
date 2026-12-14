"""Measured space from completed bars. Never uses a subsequent fill or high."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from edge93_signal import Entry
from prepare import aggregate
from sync102_limit import confirm
from sync102_signal import check as prior
from trend70_signals import snap
from value75_signals import reward
from verify_minute import require
from wave71_rank import FOUR, daily, midnight

HOUR = 3600
ARMS = (
    "base",
    "spare",
    "clear",
    "spent",
    "raw",
    "gap",
    "overlap",
    "paid",
    "plus",
    "swap",
)
NEW = ("gap", "overlap")


def check():
    prior()
    confirm()
    src = Path(__file__).with_name("space103_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(src.encode()).hexdigest()
        == "443fe22107404fc3f85686b3d4e523f79e9e74498a96f10a4c9b968a0c1434b5"
    )


@dataclass(frozen=True)
class Room:
    band: str
    base: float = 0.0
    barrier: float = 0.0
    test: float = 0.0
    objective: float = 0.0
    favorable: float = 0.0
    net_r: float = 0.0


def measure(d, entry, stop, tick, a, b, c, best):
    # All levels use direction-normalized prices, except actual order values.
    if a >= b:
        return Room("unknown")
    signed = min(2 * b - a, b + c - a)
    goal = max(tick, snap(d * signed, tick, -d))
    gain, loss = reward(entry, stop, goal, d)
    require(loss > 0)
    label = (
        "spent"
        if d * goal <= max(best, d * entry)
        else "clear"
        if gain >= loss
        else "thin"
    )
    return Room(label, d * a, d * b, d * c, goal, d * best, gain / loss)


def score_old(p, a, spec):
    d = p.side
    left = p.origin - FOUR
    i, j = a[:, 0].searchsorted([left - 86400, p.initial])
    b = a[i:j]
    if len(b) * 900 != p.initial - left + 86400 or not np.all(np.diff(b[:, 0]) == 900):
        return Room("unknown")
    prev = b[:96]
    actual = b[96:]
    if (
        not (prev[:, 5].reshape(6, 16).sum(axis=1) > 0).all()
        or not (actual[:, 5] > 0).any()
    ):
        return Room("unknown")
    start = min(d * prev[prev[:, 5] > 0, 3 if d > 0 else 2])
    best = max(d * actual[actual[:, 5] > 0, 2 if d > 0 else 3])
    return measure(
        d, p.entry, p.stop, float(spec["tickSz"]), start, d * p.level, d * p.level, best
    )


def breaks(x, good, d):
    o, h, l, c = (d * x[:, k] for k in (1, 2 if d > 0 else 3, 3 if d > 0 else 2, 4))
    if len(x) < 26:
        return

    def prior24(v):
        return np.lib.stride_tricks.sliding_window_view(v, 24)[:-1]

    tops = prior24(h).max(axis=1)
    bottoms = prior24(l).min(axis=1)
    ok = good & (h > l) & (x[:, 5] > 0)
    eligible = (
        (c[24:] > tops)
        & (2 * (c[24:] - o[24:]) >= h[24:] - l[24:])
        & (2 * c[24:] >= h[24:] + l[24:])
        & ok[24:]
        & prior24(ok).all(axis=1)
    )
    for pos in np.flatnonzero(eligible):
        i = pos + 24
        a, b = bottoms[pos], tops[pos]
        probe = False
        for j in range(i + 1, min(i + 7, len(x))):
            if not ok[j] or c[j] <= b:
                break
            if l[j] < l[j - 1]:
                probe = True
            if probe and c[j] > o[j] and 2 * c[j] >= h[j] + l[j]:
                yield i, j, a, b, min(l[i + 1 : j + 1]), max(h[i : j + 1])
                break


def proposal(s, spec, d, x, event, info):
    i, j, a, b, c, best = event
    mom, rank, liq, n = info
    tick = float(spec["tickSz"])
    bar = x[j]
    hi, lo = (2, 3) if d == 1 else (3, 2)
    entry = round(snap(bar[hi], tick, d) + d * tick, 12)
    stop = round(snap(d * c, tick, -d) - d * tick, 12)
    if min(entry, stop) <= 0 or d * (entry - stop) < 0.012 * entry:
        return None
    room = measure(d, entry, stop, tick, a, b, c, best)
    at = int(bar[0]) + HOUR
    origin = int(x[i, 0]) + HOUR
    loc = (bar[4] - bar[lo]) / (bar[hi] - bar[lo])
    source = "gap" if c > b else "overlap"
    p = Entry(
        s=s,
        m=spec["market"],
        side=d,
        kind="MM_" + source.upper(),
        rank=rank,
        drive=origin - HOUR,
        t=at,
        entry=entry,
        stop=stop,
        score=round((n - rank) / (n - 1) + abs(mom) + loc, 10),
        momentum=mom,
        liquidity=liq,
        count=n,
        level=d * b,
        pushes=2,
        hours=1,
        first_stop=stop,
        near=stop,
        burst=False,
        follow=False,
        flag=False,
        origin=origin,
        source=source,
        netroom=room.net_r,
        span=b - a,
        method="bank",
        initial=at,
        listed=at,
        first_price=entry,
        before=d * a,
        settle=float(bar[4]),
    )
    return p, room


def scan(data, specs, ranks, lo, hi):
    leaders = daily(data, specs, ranks)
    seen = {}
    for s, (a, _) in data.items():
        for chunk in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
            align = np.flatnonzero(chunk[:, 0] % HOUR == 0)
            if not len(align):
                continue
            b = chunk[align[0] :]
            if len(b) < 104:
                continue
            hourly = b[: len(b) // 4 * 4].reshape(-1, 4, 6)
            x = aggregate(hourly)
            for d in (1, -1):
                for event in breaks(x, hourly[:, -1, 5] > 0, d):
                    t = int(x[event[1], 0]) + HOUR
                    if not lo <= t < hi:
                        continue
                    dt = midnight(t)
                    info = leaders.get((s, dt))
                    if not info or d * info[0] <= 0 or 2 * info[1] > info[3]:
                        continue
                    pair = proposal(s, specs[s], d, x, event, info)
                    if not pair:
                        continue
                    p, r = pair
                    old = seen.get((s, dt))
                    if not old or (p.t, -p.origin) < (old[0].t, -old[0].origin):
                        seen[s, dt] = p, r
    return sorted(seen.values(), key=lambda v: (v[0].t, -v[0].score, v[0].s))


def accept(arm, p, r):
    if p.source in NEW:
        return arm in ("raw", p.source) or (
            arm in ("plus", "paid", "swap") and p.source == "gap" and r.band == "clear"
        )
    return (
        arm in ("base", "plus")
        or (arm in ("spare", "swap") and r.band != "spent")
        or (arm in ("spent", "clear") and r.band == arm)
    )


def select(arm, old, extra):
    require(arm in ARMS)
    kept = {}
    for p, r in old + extra:
        if accept(arm, p, r):
            kept.setdefault((p.s, p.t), p)
    return sorted(kept.values(), key=lambda p: (p.t, -p.score, p.s))
