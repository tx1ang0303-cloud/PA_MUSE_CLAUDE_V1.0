"""Closed-session level rejection. Positive coordinates point in the intended direction."""

import json
from dataclasses import asdict

import numpy as np

from allocation import SplitPlan, money, quality
from archive import utc
from retest import funded
from retest_source import DATES
from structure import project
from verify_minute import require

WINDOWS = dict(DATES, transfer=(utc("2026-06-01") // 1000, DATES["late"][1]))
SAMPLES = tuple(WINDOWS)


def session_ids(z, market):
    return (z[:, 0] + 28800 - 1) // 86400 if market == "crypto" else z[:, 7]


def complete(z, stock):
    if stock:
        return (
            len(z) in (7, 13)
            and z[-1, 0] == z[-1, 7] + 900
            and np.all(np.diff(z[:, 0]) == 1800)
        )
    return (
        len(z) == 6
        and (z[-1, 0] + 28800) % 86400 == 0
        and np.all(np.diff(z[:, 0]) == 14400)
    )


def plan(s, market, tick, a, b, z, kind, d, level, one, two):
    row = z[-1]
    end = int(row[0])
    high, low = (row[2], row[3]) if d > 0 else (row[3], row[2])
    enter = project(high, tick, d > 0, d)
    stop = project(low, tick, d < 0, -d)
    if d * (money(enter) - money(stop)) < money("0.0042") * (
        money(enter) + money(stop)
    ):
        return
    label = ("H1" if d > 0 else "L1") if kind == "hold" else "range_failure"
    partial = project(one, tick, d < 0)
    target = project(two, tick, d < 0)
    level_row = a if kind == "hold" else b
    origin = int(
        level_row[
            np.flatnonzero(
                level_row[:, 2 if (kind == "hold") == (d > 0) else 3] == level
            )[0],
            0,
        ]
    )
    key = f"pa1/{market}/{s}/{end}/{label}/{d}"
    p = SplitPlan(
        key,
        s,
        market,
        label,
        d,
        end,
        end + 900,
        enter,
        stop,
        target,
        int(row[7]) or None,
        end,
        origin,
        int(b[-1, 0]),
        end,
        partial,
        True,
    )
    score = quality(p)
    if score:
        return dict(
            **asdict(p),
            family=kind,
            edge=float(level),
            score=score,
            reserved=0,
            day_a=int(a[-1, 0]),
            day_b=int(b[-1, 0]),
            index=len(z),
            a_high=float(a[:, 2].max()),
            a_low=float(a[:, 3].min()),
            b_high=float(b[:, 2].max()),
            b_low=float(b[:, 3].min()),
            b_close=float(b[-1, 4]),
        )


def assess(s, market, tick, a, b, z, *, owner):
    require(
        owner == "system"
        and market in ("stock", "crypto")
        and np.isfinite(tick)
        and tick > 0
    )
    stock = market == "stock"
    if not complete(a, stock) or not complete(b, stock) or not len(z):
        return
    t, o, h, l, c, v, seq, cut = z.T
    end = int(t[-1])
    if stock and end + 3600 > cut[-1] or not stock and (end + 28800) % 86400 == 0:
        return
    d = 1 if c[-1] > o[-1] else -1
    if o[-1] == c[-1] or d * (2 * money(c[-1]) - money(h[-1]) - money(l[-1])) < 0:
        return
    x = np.concatenate([a, b, z])
    ids = session_ids(x, market)
    require(
        len(np.unique(ids)) == 3
        and ids[0]
        == ids[len(a) - 1]
        < ids[len(a)]
        == ids[-len(z) - 1]
        < ids[-len(z)]
        == ids[-1]
    )
    if (
        (np.diff(x[:, 6]) != 1).any()
        or np.any(x[:, 5] <= 0)
        or np.any(x[:, 2] > x[:, 3] * 1.30)
        or np.any(abs(x[1:, 1] / x[:-1, 4] - 1) > 0.30)
    ):
        return
    if not stock and np.any(np.diff(x[:, 0]) != 14400):
        return
    if stock and (t[0] - b[-1, 0] > 7 * 86400 or np.any(np.diff(t) != 1800)):
        return

    def bounds(y):
        return (max(y[:, 2]), min(y[:, 3])) if d > 0 else (min(y[:, 3]), max(y[:, 2]))

    ahead, back = bounds(a)
    extreme, near = bounds(b)
    values = d * (l if d > 0 else h)

    def first(px):
        return np.all(values[:-1] > d * px)

    follow = (
        d * (b[-1, 4] - b[0, 1]) > 0
        and d * (b[-1, 4] - ahead) > 0
        and first(ahead)
        and d * o[-1] > d * ahead
        and values[-1] <= d * ahead
        and d * c[-1] > d * ahead
    )
    reject = (
        first(near) and values[-1] < d * near and d * near < d * c[-1] < d * extreme
    )
    if follow == reject:
        return
    if follow:
        return plan(
            s,
            market,
            tick,
            a,
            b,
            z,
            "hold",
            d,
            ahead,
            extreme,
            2 * money(extreme) - money(ahead),
        )
    against = d * (b[-1, 4] - b[0, 1]) < 0 and d * (b[-1, 4] - back) < 0
    return plan(
        s,
        market,
        tick,
        a,
        b,
        z,
        "counter" if against else "fade",
        d,
        near,
        (money(extreme) + money(near)) / 2,
        extreme,
    )


def scan(x, s, market, tick, n):
    start, end = WINDOWS[n]
    t, o, h, l, c, v, seq, cut = x.T
    require(
        np.isfinite(x).all()
        and np.all(
            (l > 0) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c)) & (v >= 0)
        )
        and np.all(np.diff(t) > 0)
        and np.all(t % 900 == 0)
        and (np.all(cut == 0) if market == "crypto" else np.all(cut > 0))
    )
    groups = np.split(x, np.flatnonzero(np.diff(session_ids(x, market))) + 1)
    for a, b, day in zip(groups, groups[1:], groups[2:]):
        if day[-1, 0] < start or day[0, 0] >= end:
            continue
        for j, bar in enumerate(day):
            if (
                not start <= bar[0] < end
                or (market == "crypto" and bar[0] + 74 * 3600 > end)
                or (market == "stock" and bar[7] >= end)
            ):
                continue
            p = assess(s, market, tick, a, b, day[: j + 1], owner="system")
            if p:
                yield dict(**p, period=n, coverage=int(n != "new" or funded(p["end"])))


def signals(src):
    specs = json.loads((src / "specs.json").read_text())
    out = []
    with np.load(src / "frames.npz") as f:
        for k in sorted(f.files):
            n, s = k.split("_")
            x = f[k]
            out.extend(
                scan(
                    x,
                    s,
                    "stock" if x[0, 7] > 0 else "crypto",
                    float(specs[s]["tickSz"]),
                    n,
                )
            )
    out.sort(key=lambda r: (r["end"], r["symbol"]))
    require(len(out) == len(set(x["key"] for x in out)))
    return out
