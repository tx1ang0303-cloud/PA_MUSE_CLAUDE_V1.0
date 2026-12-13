"""Only change timing of a validated higher-timeframe system plan."""

from dataclasses import replace
from decimal import Decimal as D

import numpy as np

from allocation import money, quality
from structure import project
from verify_minute import require

POLICIES = ("focus", "filter", "fifteen", "five", "hybrid")


def closed(z, d):
    o, h, l, c = map(money, (z[0, 1], max(z[:, 2]), min(z[:, 3]), z[-1, 4]))
    return (d * o, d * (h if d == 1 else l), d * (l if d == 1 else h), d * c)


def qualifies(p, anchor, minutes):
    require(type(p.side) is int and p.side in (-1, 1) and quality(p) > 0)
    require(
        minutes.shape == (15, 6)
        and np.array_equal(minutes[:, 0], np.arange(p.end - 900, p.end, 60))
    )
    require(anchor.shape == (8,) and anchor[0] == p.extreme_end < p.end)
    both = np.vstack((anchor[:6], minutes))
    require(
        np.isfinite(both).all()
        and np.all(both[:, 5] >= 0)
        and np.all(both[:, 3] > 0)
        and np.all(both[:, 3] <= np.minimum(both[:, 1], both[:, 4]))
        and np.all(both[:, 2] >= np.maximum(both[:, 1], both[:, 4]))
    )
    d = p.side

    def strong(o, h, l, c):
        return c > o and c * 2 >= h + l

    impulse = strong(*closed(both[:1], d))
    _, last_hi, last_lo, last = closed(minutes[5:10], d)
    bar = closed(minutes[10:], d)
    micro = strong(*bar) and bar[3] > last and 2 * bar[3] > last_hi + last_lo
    return bool(np.all(both[:, 5] > 0)), impulse, micro


def candidate(p, minutes, tick):
    d = p.side
    price = project(
        minutes[:, 2].max() if d == 1 else minutes[:, 3].min(), tick, d == 1, d
    )
    if d * (money(price) - money(p.entry)) > 0:
        return None
    entry, stop, half = map(money, (price, p.stop, p.partial))
    if d * (entry - stop) < D("0.0042") * (entry + stop):
        return None
    collar = entry * D("0.0005")
    if d * (half - entry) < 4 * (collar + D("0.0019") * (entry + d * collar + half)):
        return None
    trial = replace(p, entry=price)
    return trial if quality(trial) > 0 else None


def upgrade(p, q):
    if q is None or replace(q, entry=p.entry) != p or quality(q) <= quality(p):
        return False
    d = p.side

    def proceeds(r, px, rate):
        entry = money(r.entry) * (1 + d * D("0.0005"))
        return d * (money(px) - entry) - (entry + money(px)) * D(rate) / 10000

    return all(
        proceeds(q, px, b) > proceeds(p, px, b) > 0
        for b in (7, 14, 19)
        for px in (p.partial, p.target)
    )


def propose(p, anchor, minutes, tick, *, owner):
    if owner != "system" or not np.isfinite(tick) or tick <= 0:
        raise ValueError("system-only with tick")
    valid, impulse, micro = qualifies(p, anchor, minutes)
    selected = {"focus": p, "hybrid": p}
    if valid and impulse and micro:
        selected["filter"] = p
        for key, k in (("five", 5), ("fifteen", 15)):
            q = candidate(p, minutes[-k:], tick)
            if q is not None:
                selected[key] = q
                if key == "five" and upgrade(p, q):
                    selected["hybrid"] = q
    log = dict(
        key=p.key,
        market=p.market,
        symbol=p.symbol,
        end=p.end,
        side=p.side,
        valid=int(valid),
        impulse=int(impulse),
        micro=int(micro),
        score=quality(p),
        **{name: selected[name].entry if name in selected else "" for name in POLICIES},
        five_score=quality(selected["five"]) if "five" in selected else 0,
    )
    return selected, log
