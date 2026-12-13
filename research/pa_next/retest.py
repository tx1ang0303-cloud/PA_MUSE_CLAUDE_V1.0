"""Double-test rejection after a confirmed swing. Only closed bars are accepted."""

from dataclasses import asdict

import numpy as np

from allocation import SplitPlan, money, quality
from retest_source import DATES, utc
from structure import project
from verify_minute import require


def funded(t):
    return utc("2022-01-17T08:00") // 1000 <= t and (
        t + 74 * 3600 <= utc("2022-02-22T16:00") // 1000
        or t >= utc("2022-02-26T08:00") // 1000
    )


def assess(z, s, market, tick, *, owner):
    require(
        owner == "system"
        and market in ("crypto", "stock")
        and np.isfinite(tick)
        and tick > 0
    )
    require(z.shape == (24, 8) and np.isfinite(z).all())
    t, o, h, l, c, v, seq, cut = z.T
    require(
        np.all((l > 0) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c)) & (v >= 0))
        and np.all(np.diff(t) > 0)
        and (t % 900 == 0).all()
    )
    if (
        np.any(np.diff(seq) != 1)
        or np.any(v <= 0)
        or np.any(h > l * 1.30)
        or np.any(abs(o[1:] / c[:-1] - 1) > 0.3)
    ):
        return None
    at = int(t[-1])
    if market == "stock":
        require((cut > 0).all())
        if at + 3600 > cut[-1]:
            return None
    else:
        require((cut == 0).all() and np.all(np.diff(t) == 14400))
    d = 1 if c[-1] > o[-1] else -1
    if c[-1] == o[-1] or d * (2 * money(c[-1]) - money(h[-1]) - money(l[-1])) < 0:
        return None
    high, low = (h, l) if d == 1 else (-l, -h)
    # The latest 2+2 pivot must qualify; never search backwards for a better fit.
    a = next(
        (
            i
            for i in range(20, 10, -1)
            if low[i] < min(low[i - 2], low[i - 1], low[i + 1], low[i + 2])
        ),
        None,
    )
    if a is None or not (
        low[-1] <= low[a] < min(low[a + 1 : -1]) and d * c[-1] > low[a]
    ):
        return None
    b = a + 1 + int(np.argmax(high[a + 1 : -1]))
    if cut[b] != cut[-1]:
        return None
    peak = float(d * high[b])
    pivot = float(d * low[a])
    entry = project(float(d * high[-1]), tick, d == 1, d)
    stop = project(float(d * low[-1]), tick, d == -1, -d)
    partial = project(peak, tick, d == -1)
    target = project(2 * money(peak) - money(pivot), tick, d == -1)
    if d * (money(entry) - money(stop)) < money("0.0042") * (
        money(entry) + money(stop)
    ):
        return None
    tag = "range_failure"
    key = f"pa1/{market}/{s}/{at}/{tag}/{d}"
    p = SplitPlan(
        key,
        s,
        market,
        tag,
        d,
        at,
        at + 900,
        entry,
        stop,
        target,
        int(cut[-1]) or None,
        at,
        int(t[a]),
        int(t[b]),
        at,
        partial,
        True,
    )
    score = quality(p)
    if not score:
        return None
    top = max(high[a - 10 : a])
    bottom = min(low[a - 10 : a])
    family = (
        "flag"
        if high[b] > top and low[a] > bottom
        else "lower"
        if high[b] < top and low[a] < bottom
        else "mixed"
    )
    r = asdict(p)
    del r["gate"]
    return dict(
        **r,
        family=family,
        edge=pivot,
        peak=peak,
        previous_high=float(d * top),
        previous_low=float(d * bottom),
        score=score,
        reserved=0,
    )


def scan(data, s, market, tick, name):
    start, end = DATES[name]
    t, o, h, l, c, v, seq, cut = data.T
    # A break must be at or beyond the lowest/highest of the last three bars.
    w = np.lib.stride_tricks.sliding_window_view
    potential = ((l[3:] <= w(l, 3)[:-1].min(axis=1)) & (c[3:] > o[3:])) | (
        (h[3:] >= w(h, 3)[:-1].max(axis=1)) & (c[3:] < o[3:])
    )
    for j in np.flatnonzero(potential) + 3:
        if (
            j < 23
            or not start <= t[j] < end
            or (market == "crypto" and t[j] + 74 * 3600 > end)
            or (market == "stock" and cut[j] >= end)
        ):
            continue
        r = assess(data[j - 23 : j + 1], s, market, tick, owner="system")
        if r:
            yield dict(
                **r, period=name, coverage=int(name != "new" or funded(r["end"]))
            )


def signals(folder, name):
    import json

    from retest_source import COINS, STOCKS

    meta = json.loads((folder / "specs.json").read_text())
    rows = []
    with np.load(folder / "frames.npz") as z:
        for s in COINS + (STOCKS if name == "late" else []):
            key = name + "_" + s
            rows.extend(
                scan(
                    z[key],
                    s,
                    "crypto" if s in COINS else "stock",
                    float(meta[s]["tickSz"]),
                    name,
                )
            )
    rows.sort(key=lambda r: (r["end"], r["symbol"]))
    require(len(rows) == len({r["key"] for r in rows}))
    return rows
