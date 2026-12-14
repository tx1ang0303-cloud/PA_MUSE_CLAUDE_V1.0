"""First adverse probe after a directional five-bar micro channel. No order IO."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from edge93_signal import draft
from prepare import aggregate
from recover100_cooldown import check as prior
from trend70_signals import snap
from triangle88_signal import Idea
from verify_minute import require
from wave71_rank import FOUR, daily, midnight

KINDS = ("launch", "repeat", "box")
ARMS = ("base", *KINDS, *("plus_" + s for s in KINDS), "plus_all", "avoid", "rotate")


def check():
    prior()
    require(
        sha256(
            Path(__file__)
            .with_name("channel101_protocol.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "5b684de248f199d0e3f3fde23fb0405d4c904e977a8adb7d8147bfb8c7ca99cb"
    )


def orient(x, d):
    return (
        d * x[:, 1],
        d * x[:, 2 if d > 0 else 3],
        d * x[:, 3 if d > 0 else 2],
        d * x[:, 4],
    )


def tight(o, h, l, c):
    steps = np.diff(l)
    return bool(
        len(o) == 5
        and np.all(steps >= 0)
        and np.sum(steps > 0) >= 3
        and np.sum(c > o) >= 3
        and c[4] > h[0]
        and h[4] > max(h[:4])
    )


def events(x, ok, d):
    o, h, l, c = orient(x, d)
    good = ok & (h > l) & (x[:, 5] > 0)
    for i in np.flatnonzero(l[1:] < l[:-1]) + 1:
        if i < 17 or not good[i - 17 : i + 1].all() or 2 * c[i] < l[i - 5] + h[i - 1]:
            continue
        if not tight(o[i - 5 : i], h[i - 5 : i], l[i - 5 : i], c[i - 5 : i]):
            continue
        kind = "box"
        earlier = -1
        if c[i - 1] > max(h[i - 17 : i - 5]):
            kind = "launch"
            for k in range(i - 11, i - 5):
                if c[k] > max(h[k - 6 : k]) and any(l[k + 1 : i - 4] < l[k : i - 5]):
                    kind = "repeat"
                    earlier = k
                    break
        yield int(i), kind, earlier


def plan(s, spec, x, d, i, kind, earlier, info):
    mom, rank, liq, n = info
    tick = float(spec["tickSz"])
    a, b = (2, 3) if d > 0 else (3, 2)
    high, low = x[i, a], x[i, b]
    entry = round(snap(high, tick, d) + d * tick, 12)
    stop = round(snap(low, tick, -d) - d * tick, 12)
    if min(entry, stop) <= 0 or d * (entry - stop) < 0.012 * entry:
        return None
    location = (x[i, 4] - low) / (high - low)
    score = round((n - rank) / (n - 1) + abs(mom) + location, 10)
    at = int(x[i, 0]) + FOUR
    stamp = int(x[earlier, 0]) + FOUR if earlier >= 0 else 0
    return Idea(
        s,
        spec["market"],
        d,
        "MC_" + kind.upper(),
        rank,
        at - FOUR,
        at,
        entry,
        stop,
        score,
        mom,
        liq,
        n,
        float(high),
        1 + int(kind == "repeat"),
        4,
        stop,
        stop,
        False,
        False,
        False,
        at,
        kind,
        span=float(abs(x[i - 1, a] - x[i - 5, b])),
        pivot=str(stamp),
    )


def scan(data, specs, ranks, lo, hi):
    leaders = daily(data, specs, ranks)
    best = {}
    for s, (a, _) in data.items():
        for chunk in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
            aligned = np.flatnonzero(chunk[:, 0] % FOUR == 0)
            if not aligned.size:
                continue
            first = aligned[0]
            n = (len(chunk) - first) // 16
            if n < 18:
                continue
            b = chunk[first : first + n * 16].reshape(n, 16, 6)
            x = aggregate(b)
            ok = b[:, -1, 5] > 0
            for d in (1, -1):
                for i, kind, earlier in events(x, ok, d):
                    t = int(x[i, 0]) + FOUR
                    if not lo <= t < hi:
                        continue
                    dt = midnight(t)
                    info = leaders.get((s, dt))
                    if not info or d * info[0] <= 0 or info[1] > info[3] // 2:
                        continue
                    p = plan(s, specs[s], x, d, i, kind, earlier, info)
                    if p:
                        best.setdefault(
                            (s, dt, kind), replace(draft(p, a), method="bank")
                        )
    return sorted(best.values(), key=lambda p: (p.t, -p.score, p.s, p.source))


def chasing(p, a):
    t = p.t
    j = int(a[:, 0].searchsorted(t))
    if (
        t % FOUR
        or j < 80
        or not np.array_equal(a[j - 80 : j, 0], np.arange(t - 5 * FOUR, t, 900))
    ):
        return False
    b = a[j - 80 : j].reshape(5, 16, 6)
    x = aggregate(b)
    if not np.all((b[:, -1, 5] > 0) & (x[:, 2] > x[:, 3]) & (x[:, 5] > 0)):
        return False
    return tight(*orient(x, p.side))


def select(old, added, arm, too_late):
    require(arm in ARMS)
    selected = {}
    if arm not in KINDS:
        for p in old:
            if arm in ("avoid", "rotate") and (p.s, p.t) in too_late:
                continue
            selected[p.s, p.t] = p
    key = "launch" if arm == "rotate" else arm.removeprefix("plus_")
    for p in added:
        if key == "all" or p.source == key:
            selected.setdefault((p.s, p.t), p)
    return sorted(selected.values(), key=lambda p: (p.t, -p.score, p.s))
