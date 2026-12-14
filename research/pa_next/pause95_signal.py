"""Closed four-hour compression and outside-bar pauses in the daily lead group."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from lock94_trade import check as previous
from prepare import aggregate
from trend70_signals import snap
from triangle88_signal import Idea
from verify_minute import require
from wave71_rank import FOUR, daily, midnight

ARMS = ("bank", "ii", "ioi", "turn", "both", "alone")
PAUSES = ("ii", "ioi", "flip_ii", "flip_ioi")


def check():
    previous()
    spec = Path(__file__).with_name("pause95_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(spec.encode()).hexdigest()
        == "6c82d7b4c8f31f90f2bf3f75562d9ebba8151b606e1ad35e4e90639d1e17e902"
    )


def inside(h, l):
    return (h[1:] <= h[:-1]) & (l[1:] >= l[:-1]) & ((h[1:] < h[:-1]) | (l[1:] > l[:-1]))


def points(x, ok):
    h, l = x[:, 2], x[:, 3]
    within = inside(h, l)
    out = (h[1:] > h[:-1]) & (l[1:] < l[:-1])
    live = ok & (h > l)
    good = live[:-3] & live[1:-2] & live[2:-1] & live[3:]
    ii = within[1:-1] & within[2:]
    ioi = within[:-2] & out[1:-1] & within[2:]
    for n in np.flatnonzero(good & (ii | ioi)):
        yield int(n + 3), "ii" if ii[n] else "ioi"


def shape(x, ok, j, kind, sign):
    r = x[j]
    if r[4] == r[1]:
        return
    side = 1 if r[4] > r[1] else -1
    if side * (2 * r[4] - r[2] - r[3]) < -1.0e-12 * r[4]:
        return
    if sign == side:
        return kind
    k = j - (2 if kind == "ii" else 1)
    i = 2 if sign > 0 else 3
    if (
        k < 18
        or not ok[k - 18 : k].all()
        or sign * x[k, i] <= max(sign * x[k - 18 : k, i])
    ):
        return
    return "flip_" + kind


def setup(s, spec, x, j, source, leader):
    mom, rank, liq, n = leader
    d = 1 if x[j, 4] > x[j, 1] else -1
    tick = float(spec["tickSz"])
    a, b = (2, 3) if d == 1 else (3, 2)
    level = x[j, a]
    entry = round(snap(level, tick, d) + d * tick, 12)
    stop = round(snap(x[j - 1, b], tick, -d) - d * tick, 12)
    if min(entry, stop) <= 0 or d * (entry - stop) < 0.012 * entry:
        return
    loc = (x[j, 4] - x[j, b]) / (level - x[j, b])
    score = round((n - rank) / (n - 1) + abs(mom) + loc, 10)
    t = int(x[j, 0]) + FOUR
    return Idea(
        s,
        spec["market"],
        d,
        source.upper(),
        rank,
        midnight(t),
        t,
        entry,
        stop,
        score,
        mom,
        liq,
        n,
        float(level),
        0,
        4,
        stop,
        stop,
        False,
        False,
        False,
        t,
        source,
        narrow=True,
        span=float(x[j - 1, 2] - x[j - 1, 3]),
    )


def scan(data, specs, ranks, lo, hi):
    eligible = daily(data, specs, ranks)
    seen = set()
    result = []
    for s, (a, _) in data.items():
        for chunk in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
            i = np.flatnonzero(chunk[:, 0] % FOUR == 0)
            if not len(i):
                continue
            n = (len(chunk) - i[0]) // 16
            if n < 4:
                continue
            b = chunk[i[0] : i[0] + n * 16].reshape(n, 16, 6)
            x = aggregate(b)
            ok = b[:, -1, 5] > 0
            for j, kind in points(x, ok):
                t = int(x[j, 0]) + FOUR
                date = midnight(t)
                info = eligible.get((s, date))
                if (
                    t < lo
                    or t >= hi
                    or not info
                    or info[1] > info[3] // 2
                    or info[0] == 0
                ):
                    continue
                source = shape(x, ok, j, kind, 1 if info[0] > 0 else -1)
                if not source or (s, date, source) in seen:
                    continue
                p = setup(s, specs[s], x, j, source, info)
                if p:
                    result.append(p)
                    seen.add((s, date, source))
    return sorted(result, key=lambda p: (p.t, -p.score, p.s))


def select(base, extra, arm):
    require(arm in ARMS)
    include = {
        "bank": (),
        "ii": ("ii",),
        "ioi": ("ioi",),
        "turn": PAUSES[2:],
        "both": PAUSES[:2],
        "alone": PAUSES[:2],
    }[arm]
    lookup = {} if arm == "alone" else {(p.s, p.t): p for p in base}
    for p in extra:
        if p.source in include:
            lookup.setdefault((p.s, p.t), p)
    return sorted(lookup.values(), key=lambda p: (p.t, -p.score, p.s))
