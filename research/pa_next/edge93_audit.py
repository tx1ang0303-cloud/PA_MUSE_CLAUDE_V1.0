"""Verify archived prices and passive executions independently on interval prefixes."""

import sys
from collections import defaultdict
from math import ceil, floor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from boost92_data import load as annual
from compare import export, loadcsv
from edge93_data import load as newer
from edge93_signal import LIMITS, check
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def bars(a, l, r):
    i, j = a[:, 0].searchsorted([l, r])
    return a[i:j]


def proposal(z, a, tick):
    d, t, initial, origin, listed = map(
        int, [z[k] for k in ("side", "t", "initial", "origin", "listed")]
    )
    e, stop, l, c, pre, old = map(
        float,
        [z[k] for k in ("entry", "stop", "level", "settle", "before", "first_price")],
    )
    k = z["arm"]
    require(
        initial <= listed <= t < initial + 28800
        and t == listed + 900 * (z["mode"] == "delay")
    )
    require(d * (e - stop) >= 0.012 * e - 1e-8)
    up, dn = (2, 3) if d > 0 else (3, 2)
    prev = bars(a, origin - 28800, origin - 14400)
    recent = bars(a, initial - 14400, initial)
    require(len(prev) == len(recent) == 16)
    close(pre, d * max((d * x[up] for x in prev if x[5] > 0), default=0))
    close(c, next(x[4] for x in reversed(recent) if x[5] > 0))
    if z["m"] == "crypto":
        b = bars(a, initial - 19 * 14400, initial - 14400)
        require(len(b) == 18 * 16)
        levels = [
            max((d * x[up] for x in s if x[5] > 0), default=d * s[0, up])
            for s in np.split(b, 18)
        ]
        close(l, d * max(levels))
    if k in LIMITS:
        v = {"after": l, "firm": l, "level": l, "halfway": 0.5 * (l + c), "prior": pre}[
            k
        ]
        close(e, (floor(v / tick + 1e-7) if d > 0 else ceil(v / tick - 1e-7)) * tick)
        require(d * (old - e) > 0 and d * (c - e) > 0)
        if k in ("after", "firm"):
            path = bars(a, initial, listed)
            require(
                len(path) * 900 == listed - initial
                and len(path) > 0
                and path[:, 5].min() > 0
            )
            require(
                min(d * path[:, dn]) > d * stop
                and np.flatnonzero(d * path[:, up] >= d * old)[0] == len(path) - 1
            )
            require(d * path[-1, 4] > d * (l if k == "after" else old))
        else:
            require(listed == initial)
    elif k == "reclaim":
        path = bars(a, initial, listed)
        require(
            len(path) * 900 == listed - initial
            and len(path) > 0
            and path[:, 5].min() > 0
        )
        low = d * path[:, dn]
        require(min(low) > d * stop and min(low) <= d * l)
        acceptable = (
            (np.minimum.accumulate(low) <= d * l)
            & (d * path[:, 4] > d * path[:, 1])
            & (d * path[:, 4] > d * l)
            & (d * path[:, 4] * 2 >= d * (path[:, 2] + path[:, 3]))
        )
        require(np.flatnonzero(acceptable)[0] == len(path) - 1)
        v = path[-1, up] / tick
        close(e, ((ceil(v - 1e-7) if d == 1 else floor(v + 1e-7)) + d) * tick)
        require(d * (e - old) <= 1e-10)
    else:
        require(k in ("bank", "subset") and e == old and listed == initial)
    if t != listed:
        r = bars(a, listed, t)
        require(len(r) == 1)
        if r[0, 5] > 0:
            low = d * r[0, dn]
            require(
                low > d * stop
                and (low > d * e if k in LIMITS else d * r[0, up] < d * e)
            )


def execution(z, p, a, tick):
    d, t, begin, initial = map(int, [z[k] for k in ("side", "t", "start", "initial")])
    require(t <= begin < initial + 28800)
    require(
        all(
            z[k] == p[k]
            for k in (
                "s",
                "t",
                "initial",
                "listed",
                "side",
                "stop",
                "entry",
                "score",
                "level",
            )
        )
    )
    if z["arm"] not in LIMITS:
        return 0
    step = 60 if "minute" in z["mode"] else 900
    price = float(z["entry"])
    close(price, float(z["fill"]))
    b = bars(a, t, begin + step)
    require(len(b) * step == begin + step - t and b[-1, 0] == begin)
    low = d * b[:, 3 if d > 0 else 2]
    through = (low <= d * price - tick + tick * 1e-7) & (b[:, 5] > 0)
    require(through[-1] and not through[:-1].any())
    intrabar = d * (b[-1, 1] - price) > -tick + tick * 1e-7
    require(int(z["intrabar"]) == int(intrabar))
    if d * (b[-1, 1] - float(z["stop"])) <= 0:
        require(z["tag"] == "gap_stop" and int(z["end"]) == begin + step)
    return int(any((low[:-1] <= d * price) & (b[:-1, 5] > 0)))


def peak(z, a, f):
    """Reconstruct favorable marked values without the entry bar's pre-fill wick."""
    step = 60 if "minute" in z["mode"] else 900
    start, end, d, part = map(int, [z[k] for k in ("start", "end", "side", "part")])
    e, u, partial, net = map(float, [z[k] for k in ("fill", "u", "partial", "net")])
    fee = 0.0019 if "stress" in z["mode"] else 0.0014
    b = bars(a, start, end)
    b = b[b[:, 5] > 0]
    require(len(b) and b[0, 0] == start)
    px = b[:, 2 if d > 0 else 3].copy()
    if int(z["intrabar"]):
        px[0] = d * max(d * e, d * b[0, 4])
    cash = np.zeros(len(b))
    for t, rate in bars(f, start + 1, end):
        j = int(b[:, 0].searchsorted(t))
        require(j > 0)
        cash[j:] += d * rate * b[j - 1, 4] * u * (0.5 if part and part <= t else 1.0)
    if part:
        idx = b[:, 0] + step >= part
        px[idx] = 0.5 * (px[idx] + partial)
    values = u * (d * (px - e) - fee * (px + e)) - cash
    if (
        z["tag"]
        in ("crossed", "gap_stop", "stop", "protected", "mark", "target", "recovery")
        and b[-1, 0] + step == end
    ):
        values = values[:-1]
    close(float(z["peak"]), max(0.0, net, max(values, default=0.0)))


def main(parent, folder, books, dest):
    check()
    dest.mkdir()
    data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    rows = loadcsv(books / "signals.csv")
    names = sorted({z["s"] for z in rows if "minute" in z["mode"]})
    minute = load(
        parent, folder / "snapshot", data, [SimpleNamespace(s=s, t=0) for s in names]
    )
    extra = {w: d for w, _, d, *_ in pairs(parent)}
    foreign = {
        "transfer": transfer(folder / "external"),
        "annual": annual(folder / "year22"),
        "next": newer(folder / "year23"),
    }

    def source(z):
        return (
            extra[z["window"]]
            if z["pool"] == "paired"
            else foreign.get(z["pool"], data)
        )

    def key(z):
        return tuple(z[k] for k in ("pool", "window", "mode", "arm", "s", "t"))

    proposals = {}
    totals = defaultdict(lambda: [0, 0, 0])
    for z in rows:
        k = key(z)
        require(k not in proposals)
        proposal(z, source(z)[z["s"]][0], float(specs[z["s"]]["tickSz"]))
        proposals[k] = z
        totals[k[:4]][0] += 1
    for z in loadcsv(books / "trades.csv"):
        k = key(z)
        feed = minute if "minute" in z["mode"] else source(z)
        totals[k[:4]][2] += execution(
            z, proposals[k], feed[z["s"]][0], float(specs[z["s"]]["tickSz"])
        )
        totals[k[:4]][1] += 1
        if z["arm"] in LIMITS:
            peak(z, *feed[z["s"]])
    result = [
        {
            "pool": p,
            "window": w,
            "mode": m,
            "arm": k,
            "plans": a,
            "fills": b,
            "touched": c,
        }
        for (p, w, m, k), (a, b, c) in totals.items()
    ]
    export(dest / "audit.csv", result)
    print("plans, fills, touches", np.sum(list(totals.values()), axis=0))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
