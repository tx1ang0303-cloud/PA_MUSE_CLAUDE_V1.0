"""Rebuild hourly features from sealed price prefixes and reconcile individual fills."""

import csv
from math import ceil, floor
from statistics import median

import numpy as np

from channel82_expiry import verify_exit
from floor72_audit import align
from verify_minute import require
from wave71_audit import close, orders
from wave71_rank import FOUR, midnight


def read_guard(root, path):
    with (root / (path + ".csv")).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if (
                r["arm"] == "guard"
                and r.get("entry_rule", "drive") == "drive"
                and r.get("route", "free") == "free"
            ):
                yield r


def baseline(parent, accounts, rolling):
    for src, path, n in (
        (accounts, "accounts/accounts", 56),
        (accounts, "accounts/trades", 65),
        (rolling, "rolling/rolling", 42),
    ):

        def ordered(rows):
            return sorted(
                rows,
                key=lambda r: (
                    r["pool"],
                    r.get("window"),
                    r["mode"],
                    r.get("start"),
                    r.get("s"),
                    r.get("t"),
                ),
            )

        count = 0
        for x, y in zip(
            ordered(read_guard(parent, path)),
            ordered(read_guard(src, path.split("/")[1])),
            strict=True,
        ):
            shared = x.keys() & y.keys()
            require(len(shared) >= n)
            # Only minute data files loaded differ from the previous universe.
            # The actual symbol count is verified against the active data below.
            if "minute" in x["mode"]:
                shared.discard("names")
            align([{k: x[k] for k in shared}], [y])
            count += 1
        require(count > 0)


def ticked(x, tick, d):
    steps = x / tick
    return round(tick * (ceil(steps - 1e-7) if d == 1 else floor(steps + 1e-7)), 12)


def candle(x, d):
    z = x[x[:, 5] > 0]
    if not len(z):
        z = x[:1]
    return (
        d * z[0, 1],
        max(d * z[:, 2 if d == 1 else 3]),
        min(d * z[:, 3 if d == 1 else 2]),
        d * z[-1, 4],
    )


def features(p, prices, step):
    d = p.side
    cut = prices[:, 0].searchsorted(p.t)
    n = 4 * p.hours
    a = prices[cut - n - 1920 : cut]
    require(
        0 < p.hours < 4
        and len(a) == 1920 + n
        and a[-1, 0] == p.t - 900
        and np.all(np.diff(a[:, 0]) == 900)
    )
    require(
        p.drive == midnight(p.t)
        and p.rank <= p.count // 4
        and d * p.momentum > 0
        and min(a[-4:, 5]) > 0
    )
    old = [candle(z, d) for z in a[1920 - 18 * 16 : 1920].reshape(18, 16, 6)]
    hours = [candle(z, d) for z in a[-52:].reshape(13, 4, 6)]
    o, h, l, c = candle(a[1920:], d)
    top = max(v[1] for v in old)
    require(c > top and c > o and c > hours[-1][0] and (c - l) / (h - l) >= 0.5)
    close(top, d * p.level)
    close(
        p.score,
        round(
            (p.count - p.rank) / (p.count - 1) + abs(p.momentum) + (c - l) / (h - l), 10
        ),
    )
    start = max(i for i, r in enumerate(old) if r[2] == min(x[2] for x in old))
    count = 0
    for i in range(max(start + 1, 2), 16):
        if old[i][1] > max(r[1] for r in old[start:i]) and all(
            old[i][1] > old[j][1] for j in (i - 2, i - 1, i + 1, i + 2)
        ):
            count += 1
    require(count == p.pushes)
    entry = round(ticked(d * h, step, d) + d * step, 12)

    def stop(v):
        return round(ticked(d * v, step, -d) - d * step, 12)

    initial = stop(min(l, old[-1][2], old[-2][2]))
    near = stop(min(z[2] for z in hours[-3:]))
    expected = d * max(
        d * initial, min(d * near, d * ticked(entry * (1 - 0.012 * d), step, -d))
    )
    close(p.entry, entry)
    close(p.stop, initial)
    close(p.near, expected)
    require(d * (entry - initial) >= 0.012 * entry)
    o, h, l, c = hours[-1]
    body = c - o
    great = bool(
        body >= 0.5 * (h - l)
        and body > median(abs(r[3] - r[0]) for r in hours[:-1])
        and (c - l) / (h - l) >= 0.75
        and all(np.any(z[:, 5] > 0) for z in a[-52:-4].reshape(12, 4, 6))
    )
    require(great == p.burst and p.follow == bool(great and c > d * a[-2, 4] > top))


def verify_account(book, z, events, plans, specs, data, mode, kw, hi):
    require(int(book["fills"]) == len(z) and int(book["candidates"]) == len(plans))
    require(int(book["names"]) == len(data))
    orders(events, len(z))
    for event in events:
        i = (event["s"], int(event["decision"]))
        p = plans[i]
        t = int(event["t"])
        if event["action"] == "pending":
            require(t == p.t + kw.get("delay", 0))
            close(float(event["score"]), p.score)
        if event["action"] == "expiry":
            require(t == p.t + 2 * FOUR)
    for row in z:
        s = row["s"]
        p = plans[s, int(row["t"])]
        x = specs[s]
        close(p.entry, float(row["entry"]))
        close(p.stop, float(row["stop"]))
        require(
            p.t + kw.get("delay", 0) <= int(row["start"]) < p.t + 2 * FOUR
            and int(row["end"]) <= hi
        )
        require(p.drive == int(row["drive"]) and p.hours == int(row["hours"]))
        r = dict(row)
        for field in ("touch", "extended", "end"):
            r[field] = int(r[field])
        r["exit"] = float(r["exit"])
        verify_exit(
            r,
            p,
            data[s],
            float(x["tickSz"]),
            p.flag and book["arm"] != "guard",
            mode,
            kw,
            hi,
            x,
        )
    for field in ("net", "gross", "funding", "back"):
        close(float(book[field]), sum(float(r[field]) for r in z))
    close(float(book["net"]), float(book["before"]) + float(book["after"]))
