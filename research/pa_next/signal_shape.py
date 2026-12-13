"""Causal signal-bar screen. No orders, position services or forward price input."""

from decimal import Decimal

import numpy as np

from allocation import SplitPlan, money, quality, split_rooms
from compare import loadcsv
from payoff_study import ranking
from recent_inputs import END, SHIFT
from verify_minute import require


def check(p, family, prior, bar, minutes, *, owner):
    if (
        owner != "system"
        or type(p) is not SplitPlan
        or not p.gate
        or not quality(p)
        or family not in ("hold", "fade", "counter")
    ):
        raise ValueError("system parent required")
    if (
        prior.shape != (8,)
        or bar.shape != (8,)
        or minutes.shape != (15, 6)
        or not all(np.isfinite(a).all() for a in (prior, bar, minutes))
    ):
        raise ValueError("incomplete signal window")
    if not (
        0 < prior[0] < p.end == bar[0]
        and bar[6] == prior[6] + 1
        and np.array_equal(minutes[:, 0], np.arange(p.end - 900, p.end, 60))
    ):
        raise ValueError("invalid closed clock")
    for a in (prior, bar, *minutes):
        if not (0 < a[3] <= min(a[1], a[4]) <= max(a[1], a[4]) <= a[2] and a[5] >= 0):
            raise ValueError("malformed price bar")
    if np.any(minutes[:, 5] <= 0) or bar[5] <= 0 or prior[5] <= 0:
        return "inactive"
    if (
        bar[4] != minutes[-1, 4]
        or bar[2] < max(minutes[:, 2])
        or bar[3] > min(minutes[:, 3])
    ):
        return "conflict"
    if family == "counter":
        return "counter"
    o, h, l, c = map(money, bar[1:5])
    _, ph, pl, pc = map(money, prior[1:5])
    d = p.side
    top, back, last = (h, l, ph) if d > 0 else (l, h, pl)
    span = h - l
    if span <= 0 or d * (c - o) <= 0 or d * (c - pc) <= 0:
        return "close"
    if 4 * d * (top - c) > span:
        return "quartile"
    if 2 * d * (c - o) < span and 3 * d * (o - back) < span:
        return "body_tail"
    if d * (c - last) <= 0 and 2 * (min(h, ph) - max(l, pl)) > span:
        return "overlap"
    a, b = split_rooms(p, fee_bps=19)
    if a < Decimal(".5") or b < 1:
        return "payoff"
    return "eligible"


def deadline(p):
    return min(p.exit_by or p.end + 72 * 3600, p.end + 72 * 3600) + 60


def screen(tape, folder, recent=False):
    observations = []
    selected = []
    with np.load(folder / "frames.npz") as f:
        frames = dict(f)
    for r in loadcsv(folder / "signals.csv"):
        p = ranking(r, "floor")
        s = p.symbol
        n = r["period"]
        if recent and p.end < SHIFT:
            continue
        if not int(r["coverage"]):
            reason = "coverage"
        elif recent and deadline(p) > END:
            reason = "censored"
        else:
            a = frames[n + "_" + s]
            t = a[:, 0].searchsorted(p.end)
            require(0 < t < len(a))
            w = tape.prices(n, s)[0]
            i = w[:, 0].searchsorted(p.end)
            reason = check(
                p, r["family"], a[t - 1], a[t], w[i - 15 : i], owner="system"
            )
        observations.append(
            {
                "key": p.key,
                "symbol": s,
                "market": p.market,
                "end": p.end,
                "side": p.side,
                "family": r["family"],
                "reason": reason,
            }
        )
        if reason == "eligible":
            selected.append(dict(r, parent=p.key, parent_time=r["end"]))
    return observations, selected
