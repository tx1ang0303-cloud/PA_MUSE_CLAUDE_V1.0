"""Classify signed 4h candles before considering any post-signal observations."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import numpy as np

from entry78_reserve import check as prior
from entry78_signal import assess
from prepare import aggregate
from verify_minute import require

ARMS = ("guard", "first", "veto", "selective", "adapt", "reverse")
STATES = ("strong", "ordinary", "balance", "rejection", "unknown")
N = 19 * 16


def check():
    prior()
    p = Path(__file__).with_name("regime79_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "f8f91e9c2de50cf42ef9c79dbf4d32f2e76d874167af5297cdbc2b6734ed668c"
    )


@dataclass(frozen=True)
class Profile:
    regime: str
    votes: int
    progress: bool
    bodies: int
    separate: int
    gap: bool
    impulse: bool
    multiple: float
    wick: float
    fade: bool
    reliable: bool


def signed(bars, side):
    o, h, l, c = bars[:, 1:5].T
    if side == -1:
        return -o, -l, -h, -c
    return o, h, l, c


def classify(p, history):
    require(p.side in (-1, 1) and history.shape == (N, 6))
    require(
        np.all(np.isfinite(history))
        and history[-1, 0] + 900 == p.origin
        and np.all(np.diff(history[:, 0]) == 900)
    )
    require(
        np.all(history[:, 2] >= np.maximum(history[:, 1], history[:, 4]))
        and np.all(history[:, 3] <= np.minimum(history[:, 1], history[:, 4]))
        and np.all(history[:, 5] >= 0)
    )
    x = aggregate(history.reshape(19, 16, 6))
    o, h, l, c = signed(x, p.side)
    a, b = slice(-7, -4), slice(-4, -1)
    progress = bool(max(h[b]) > max(h[a]) and min(l[b]) > min(l[a]))
    bodies = int(sum(c[-7:-1] > o[-7:-1]))
    ranges = h - l
    separate = sum(
        1
        for i in range(13, 18)
        if min(ranges[i], ranges[i - 1]) > 0
        and 2 * (min(h[i], h[i - 1]) - max(l[i], l[i - 1]))
        < min(ranges[i], ranges[i - 1])
    )
    gap = any(c[i] > o[i] and h[i - 1] < l[i + 1] for i in range(14, 18))
    r = float(ranges[-1])
    usual = float(median(ranges[:-1]))
    require(
        r > 0
        and c[-1] > o[-1]
        and h[:-1].max() == p.side * p.level
        and c[-1] > p.side * p.level
    )
    wick = float(h[-1] - c[-1])
    impulse = bool(2 * (c[-1] - o[-1]) >= r and 4 * wick <= r)
    v = progress + int(bodies >= 4) + int(separate >= 3) + gap + impulse
    oo, _, ll, cc = signed(history[-2:], p.side)
    fade = bool(cc[-1] < min(oo[-1], ll[-2]))
    valid = bool(min(x[:, 5]) > 0 and min(history[-2:, 5]) > 0)
    if not valid:
        state = "unknown"
    elif p.pushes >= 2 and r >= 2 * usual and (3 * wick >= r or fade):
        state = "rejection"
    elif v >= 4:
        state = "strong"
    elif v <= 1:
        state = "balance"
    else:
        state = "ordinary"
    return Profile(
        state,
        v,
        progress,
        bodies,
        separate,
        gap,
        impulse,
        r / usual if usual > 0 else -1.0,
        wick / r,
        fade,
        valid,
    )


def gate(arm, regime):
    require(arm in ARMS and regime in STATES)
    if arm in ("guard", "first"):
        return arm
    if regime in ("unknown", "rejection"):
        return "skip"
    if arm == "veto":
        return "guard"
    if regime == "balance":
        return "test"
    if (arm == "adapt" and regime == "ordinary") or (
        arm == "reverse" and regime == "strong"
    ):
        return "first"
    return "guard"


def prepare(plans, data):
    cases = {k: [] for k in ARMS}
    rows = []
    for p in plans:
        x = data[p.s][0]
        j = x[:, 0].searchsorted(p.origin)
        info = classify(p, x[j - N : j])
        ideas, _ = assess(p, x)
        row = dict(
            s=p.s,
            market=p.m,
            side=p.side,
            origin=p.origin,
            entry=p.entry,
            stop=p.stop,
            level=p.level,
            pushes=p.pushes,
            raw_test=ideas["test"].t if "test" in ideas else 0,
            **asdict(info),
        )
        for arm in ARMS:
            selected = gate(arm, info.regime)
            row[arm] = 0
            if selected in ideas:
                q = ideas[selected]
                cases[arm].append(q)
                row[arm] = q.t
        rows.append(row)
    return cases, rows
