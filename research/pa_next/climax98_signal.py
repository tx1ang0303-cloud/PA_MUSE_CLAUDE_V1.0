"""Signed four-hour surges and their subsequent decisions. Offline only."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from edge93_signal import draft
from prepare import aggregate
from quality97_model import check as previous
from trend70_signals import snap
from triangle88_signal import Idea
from verify_minute import require
from wave71_rank import FOUR, daily, midnight

KINDS = ("drive", "single", "double", "cl_retest")
ARMS = ("base", *KINDS, *("add_" + s for s in KINDS))


def check():
    previous()
    require(
        sha256(
            Path(__file__)
            .with_name("climax98_protocol.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "fc31e06d5a883489dfc34bc0dcd910821ba793a4270f909758331ed4109aa8b8"
    )


def signed(x, d):
    return (
        d * x[:, 1],
        d * x[:, 2 if d > 0 else 3],
        d * x[:, 3 if d > 0 else 2],
        d * x[:, 4],
    )


def pushes(h, l, c, body, width, i):
    for k in range(i - 2, i - 9, -1):
        if (
            2 * body[k] >= width[k]
            and c[k] > max(h[k - 6 : k])
            and any(l[k + 1 : i] < l[k : i - 1])
        ):
            return k
    return -1


def events(x, ok, d):
    """(decision index, type, surge, prior push, reversal, signed invalidation).
    For each surge, future data are examined only until each respective close.
    """
    o, h, l, c = signed(x, d)
    width = h - l
    live = ok & (width > 0)
    body = c - o
    ix = np.flatnonzero(live & (2 * body >= width) & (4 * (h - c) <= width))
    for i in ix:
        if (
            i < 18
            or not np.all(live[i - 18 : i + 1])
            or c[i] <= max(h[i - 12 : i])
            or width[i] < 1.5 * np.median(width[i - 12 : i])
        ):
            continue
        k = pushes(h, l, c, body, width, i)
        mid = (h[i] + l[i]) / 2
        for r in range(i + 1, min(i + 3, len(x))):
            if not live[r]:
                break
            if (
                r == i + 1
                and k < 0
                and c[r] > max(h[i], o[r])
                and 2 * c[r] >= h[r] + l[r]
                and l[r] > mid
            ):
                yield r, "drive", i, k, -1, l[i]
            if c[r] >= min(mid, o[r]) or 3 * (c[r] - l[r]) > width[r]:
                continue
            top = max(h[i : r + 1])
            yield r, "single" if k < 0 else "double", i, k, r, top
            seen = False
            for j in range(r + 1, min(r + 6, len(x))):
                if not live[j] or h[j] >= top:
                    break
                if seen and c[j] < min(l[j - 1], o[j]) and 2 * c[j] <= h[j] + l[j]:
                    yield j, "cl_retest", i, k, r, max(h[r + 1 : j + 1])
                    break
                seen = seen or (h[j] > h[j - 1] and 2 * h[j] >= h[r] + l[r])
            break


def setup(s, spec, x, d, event, info):
    j, kind, i, k, r, invalid = event
    mom, rank, liq, n = info
    side = d if kind == "drive" else -d
    tick = float(spec["tickSz"])
    a, b = (2, 3) if side == 1 else (3, 2)
    raw = x[j, a]
    e = round(snap(raw, tick, side) + side * tick, 12)
    stop = round(snap(d * invalid, tick, -side) - side * tick, 12)
    if min(e, stop) <= 0 or side * (e - stop) < 0.012 * e:
        return
    loc = (x[j, 4] - x[j, b]) / (raw - x[j, b])
    at = int(x[j, 0]) + FOUR
    stamp = lambda q: int(x[q, 0]) + FOUR if q >= 0 else 0
    return Idea(
        s,
        spec["market"],
        side,
        "CL_" + kind.upper(),
        rank,
        stamp(i),
        at,
        e,
        stop,
        round((n - rank) / (n - 1) + abs(mom) + loc, 10),
        mom,
        liq,
        n,
        float(raw),
        1 + int(k >= 0),
        4,
        stop,
        stop,
        False,
        False,
        False,
        at,
        kind,
        span=float(x[i, 2] - x[i, 3]),
        pivot=f"{stamp(k)},{stamp(r)}",
    )


def scan(data, specs, ranks, lo, hi):
    leaders = daily(data, specs, ranks)
    best = {}
    for s, (a, _) in data.items():
        for chunk in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
            start = np.flatnonzero(chunk[:, 0] % FOUR == 0)
            if not len(start):
                continue
            n = (len(chunk) - start[0]) // 16
            if n < 20:
                continue
            b = chunk[start[0] : start[0] + n * 16].reshape(n, 16, 6)
            x = aggregate(b)
            ok = b[:, -1, 5] > 0
            for d in (1, -1):
                for ev in events(x, ok, d):
                    j, kind, i, *_ = ev
                    t = int(x[j, 0]) + FOUR
                    if not lo <= t < hi:
                        continue
                    info = leaders.get((s, midnight(int(x[i, 0]) + FOUR)))
                    if not info or d * info[0] <= 0 or info[1] > info[3] // 2:
                        continue
                    p = setup(s, specs[s], x, d, ev, info)
                    if not p:
                        continue
                    key = s, midnight(t), kind
                    old = best.get(key)
                    if old is None or (p.t, -p.drive) < (old.t, -old.drive):
                        best[key] = replace(draft(p, a), method="bank")
    return sorted(best.values(), key=lambda p: (p.t, -p.score, p.s, p.source))


def merge(base, candidates, arm):
    require(arm in ARMS)
    require(all(p.source not in KINDS for p in base))
    chosen = {(p.s, p.t): p for p in base} if arm not in KINDS else {}
    source = arm.removeprefix("add_")
    for p in candidates:
        if p.source == source:
            chosen.setdefault((p.s, p.t), p)
    return sorted(chosen.values(), key=lambda p: (p.t, -p.score, p.s))
