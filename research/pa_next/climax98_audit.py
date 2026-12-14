"""Recompute daily context, directional structure and execution on raw historical prefixes."""

import sys
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from boost92_review import group
from climax98_data import load as side24
from climax98_signal import KINDS, check
from compare import export
from edge93_audit import bars, execution, peak
from pause95_audit import first_touch, leadership
from pause95_review import major, matched
from quality97_prepare import tapes
from trend70_data import date
from triangle88_minute import load
from value75_panel import panel
from verify_minute import require
from wave71_audit import close

FOUR = 14400


def confirm(z, a, tick, leaders):
    t, start, d = map(int, (z["initial"], z["drive"], z["side"]))
    first, reverse = map(int, z["pivot"].split(","))
    typ = z["source"]
    sign = d if typ == "drive" else -d
    require(t > start and (t - start) % FOUR == 0 and t - start <= 7 * FOUR)
    mom, rk, liq, n = leaders[z["s"]]
    require(
        rk <= n // 2
        and sign * mom > 0
        and (rk, liq, n) == tuple(int(z[k]) for k in ("rank", "liquidity", "count"))
    )
    close(mom, float(z["momentum"]))
    x = bars(a, start - 19 * FOUR, t)
    require(
        len(x) == (19 + (t - start) // FOUR) * 16 and np.all(np.diff(x[:, 0]) == 900)
    )
    series = []
    for b in np.split(x, len(x) // 16):
        require(b[-1, 5] > 0)
        v = b[b[:, 5] > 0]
        h, l = max(v[:, 2]), min(v[:, 3])
        require(h > l)
        series.append(
            (
                sign * v[0, 1],
                h if sign == 1 else -l,
                l if sign == 1 else -h,
                sign * v[-1, 4],
            )
        )
    o, h, l, c = map(list, zip(*series))
    i = 18
    width = [u - v for u, v in zip(h, l)]
    require(
        c[i] > max(h[i - 12 : i])
        and 2 * (c[i] - o[i]) >= width[i]
        and 4 * (h[i] - c[i]) <= width[i]
        and width[i] >= 1.5 * median(width[i - 12 : i])
    )
    earlier = [
        k
        for k in range(10, 17)
        if 2 * (c[k] - o[k]) >= width[k]
        and c[k] > max(h[k - 6 : k])
        and any(l[j - 1] > l[j] for j in range(k + 1, i))
    ]
    require(first == (start - (i - earlier[-1]) * FOUR if earlier else 0))
    require(int(z["pushes"]) == 1 + int(bool(first)))
    edge = (h[i] + l[i]) * 0.5
    j = len(x) // 16 - 1
    if typ == "drive":
        require(
            not reverse
            and not first
            and j == 19
            and c[j] > h[i]
            and c[j] > o[j]
            and c[j] * 2 >= h[j] + l[j]
            and l[j] > edge
        )
        barrier = sign * l[i]
    else:
        rev = next(
            k
            for k in range(19, min(21, j + 1))
            if c[k] < o[k] and c[k] < edge and (c[k] - l[k]) * 3 <= width[k]
        )
        high = max(h[i : rev + 1])
        require(reverse == start + (rev - i) * FOUR)
        if typ == "cl_retest":
            require(2 <= j - rev <= 5 and max(h[rev + 1 :]) < high)
            pull = next(
                k
                for k in range(rev + 1, j)
                if h[k] > h[k - 1] and 2 * h[k] >= h[rev] + l[rev]
            )
            target = next(
                k
                for k in range(pull + 1, j + 1)
                if c[k] < o[k] and c[k] < l[k - 1] and 2 * c[k] <= h[k] + l[k]
            )
            require(j == target)
            barrier = sign * max(h[rev + 1 :])
        else:
            require(rev == j and typ == ("double" if first else "single"))
            barrier = sign * high
    price = sign * (h[j] if d == sign else l[j])
    rounded = lambda v, q: round((ceil(v * q / tick - 1e-7) + 1) * q * tick, 12)
    entry = rounded(price, d)
    stop = rounded(barrier, -d)
    require(
        d * (entry - stop) >= 0.012 * entry
        and entry > 0
        and stop > 0
        and z["flag"] == "False"
    )
    loc = (c[j] - l[j] if sign == d else h[j] - c[j]) / width[j]
    for k, v in (
        ("entry", entry),
        ("stop", stop),
        ("level", price),
        ("span", width[i]),
        ("score", round((n - rk) / (n - 1) + abs(mom) + loc, 10)),
    ):
        close(float(z[k]), v)
    if "delay" == z["mode"]:
        prev = bars(a, t, t + 900)
        require(len(prev) == 1 and int(z["t"]) == t + 900)
        if prev[0, 5] > 0:
            require(
                d * prev[0, 2 if d > 0 else 3] < d * entry
                and d * prev[0, 3 if d > 0 else 2] > d * stop
            )
    else:
        require(int(z["t"]) == t)


def main(parent, folder, study, books, dest):
    check()
    dest.mkdir()
    data, specs = tapes(parent, folder)
    data["side24"] = side24(folder / "side24")
    for name in ("original", "outside"):
        data[name] = panel(parent / "raw/baseline", parent / "raw/outside", name)[0]
    plans = group(books, "signals")
    seeds = group(study, "signals")
    names = sorted({z["s"] for k, rs in plans.items() if "minute" in k[2] for z in rs})
    minutes = load(
        parent,
        folder / "fine",
        data["joint"],
        [SimpleNamespace(s=s, t=0) for s in names],
    )
    decisions = group(books, "decisions")
    trades = group(books, "trades")
    pairs = group(books, "pairs")
    accounts = group(books, "accounts")
    leads = {}
    counts = defaultdict(int)
    reviews = []
    markets = []
    changed = []
    for key, rows in accounts.items():
        pool, w, m, arm = key
        ref = (*key[:-1], "base")
        info = {"pool": pool, "window": w, "mode": m, "arm": arm}
        control = accounts[ref][0]
        z = rows[0]
        pair = pairs[key][0]
        seq = plans[key]
        feed = data[w if pool == "paired" else pool]
        d = minutes if "minute" in m else feed
        offers = {(r["s"], r["t"]): r for r in seq}
        require(len(offers) == len(seq) == len(decisions[key]) and int(z["slots"]) <= 5)
        if arm == "base":
            require(seq == [r | info for r in seeds[*key[:3], "bank"]])
        if arm.startswith("add_"):
            expected = {(r["s"], r["t"]): r | info for r in plans[ref]}
            orig = {(r["s"], r["initial"]) for r in plans[pool, w, "base", "base"]}
            for r in plans[pool, w, m, arm[4:]]:
                if (r["s"], r["initial"]) not in orig:
                    expected[r["s"], r["t"]] = r | info
            require(offers == expected)
        for p in seq:
            if p["source"] not in KINDS:
                continue
            require(p["source"] == arm.removeprefix("add_"))
            dt = (int(p["drive"]) + 28800) // 86400 * 86400 - 28800
            k = (id(feed), dt, p["m"])
            if k not in leads:
                leads[k] = leadership(feed, specs, dt, p["m"])
            s = p["s"]
            confirm(p, feed[s][0], float(specs[s]["tickSz"]), leads[k])
            counts["new_plans"] += 1
        for r in trades[key]:
            s = r["s"]
            p = offers[(s, r["t"])]
            require(r["source"] == p["source"])
            execution(r, p, d[s][0], float(specs[s]["tickSz"]))
            if r["source"] in KINDS:
                first_touch(r, d[s][0])
                counts["new_fills"] += 1
                step = 60 if "minute" in m else 900
                counts["first_bar_stops"] += int(
                    r["tag"] == "stop" and int(r["end"]) == int(r["start"]) + step
                )
                peak(r, *d[s])
        a, b = matched(trades[ref]), matched(trades[key])
        for i in sorted(a.keys() ^ b.keys()):
            r = a.get(i) or b[i]
            changed.append(
                {
                    **info,
                    "s": r["s"],
                    "t": r["t"],
                    "date": date(int(r["t"])),
                    "side": r["side"],
                    "source": r["source"],
                    "net": r["net"],
                    "change": "add" if i in b else "lost",
                }
            )
        for market in ("stock", "crypto"):
            ts = [r for r in trades[key] if r["m"] == market and r["source"] in KINDS]
            values = sorted([float(r["net"]) for r in ts], reverse=True)
            markets.append(
                {
                    **info,
                    "market": market,
                    "fills": len(ts),
                    "win": sum(x > 0 for x in values),
                    "net": sum(values),
                    "ex2": sum(values[2:]),
                    "gross": sum(float(r["gross"]) for r in ts),
                    "fees": sum(float(r["fees"]) for r in ts),
                    "funding": sum(float(r["funding"]) for r in ts),
                    "back": sum(float(r["back"]) for r in ts),
                }
            )
        close(float(z["net"]), sum(float(r["net"]) for r in b.values()))
        close(
            float(z["change_net"]),
            float(pair["common_delta"])
            + float(pair["new_net"])
            - float(pair["lost_net"]),
        )
        extra = major(pool, w, m) or (
            pool in ("side23", "side24") and m in ("base", "stress")
        )
        good = (
            arm.startswith("add_")
            and float(z["net"]) > 0
            and float(z["change_net"]) > 1e-8
            and float(z["change_worst"]) >= -1e-8
            and float(z["change_dd"]) <= 1e-8
            and float(z["change_back"]) <= 1e-8
            and int(z["positive_loss"]) <= int(control["positive_loss"])
            and int(pair["worse"]) == 0
            and float(pair["new_net"]) >= -1e-8
            and float(z["addon_net"]) >= -1e-8
        )
        reviews.append({**z, **pair, "major": int(extra), "pass": int(good)})
    require(len(reviews) == 1107)
    export(dest / "review.csv", reviews)
    export(dest / "changes.csv", changed)
    export(dest / "markets.csv", markets)
    print(
        "accounts, proposals, fills",
        len(accounts),
        sum(map(len, plans.values())),
        sum(map(len, trades.values())),
        dict(counts),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
