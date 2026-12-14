"""Recompute daily context, directional structure and execution on raw historical prefixes."""

import sys
from collections import defaultdict
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from boost92_review import group
from channel101_data import load as side21
from channel101_minute import load
from channel101_signal import KINDS, check
from climax98_data import load as side24
from compare import export
from edge93_audit import bars, execution, peak
from pause95_audit import first_touch, leadership
from pause95_review import major, matched
from quality97_prepare import tapes
from slots99_audit import audit as review_slots
from trend70_data import date
from value75_panel import panel
from verify_minute import require
from wave71_audit import close

FOUR = 14400


def context(x, side):
    b = x.reshape(-1, 16, 6)
    valid = b[:, :, 5] > 0
    highs = np.where(valid, b[:, :, 2 if side > 0 else 3] * side, -np.inf).max(axis=1)
    lows = np.where(valid, b[:, :, 3 if side > 0 else 2] * side, np.inf).min(axis=1)
    c = b[:, -1, 4] * side
    o = b[np.arange(len(b)), valid.argmax(axis=1), 1] * side
    legal = valid[:, -1] & (highs > lows)
    return highs, lows, o, c, legal


def eligible(h, l, o, c):
    return (
        sum(l[j] > l[j - 1] for j in range(1, 5)) >= 3
        and not any(l[j] < l[j - 1] for j in range(1, 5))
        and sum(c[j] > o[j] for j in range(5)) >= 3
        and c[-1] > h[0]
        and max(h[:-1]) < h[-1]
    )


def chase(a, t, d):
    b = bars(a, t - 72000, t)
    if len(b) != 80 or t % FOUR:
        return False
    h, l, o, c, valid = context(b, d)
    return bool(valid.all() and eligible(h, l, o, c))


def grid(v, tick, d):
    return round(tick * d * (ceil(v * d / tick - 1e-7) + 1), 12)


def candidates(feed, specs, lo, hi):
    # A second enumeration, independent of channel101_signal. Find every possible
    # 18-bar window by raw timestamps. Do not use the proposal list as input.
    byday = defaultdict(list)
    for s, (a, _) in feed.items():
        tick = float(specs[s]["tickSz"])
        for u in np.split(a, np.nonzero(np.diff(a[:, 0]) != 900)[0] + 1):
            if len(u) < 288:
                continue
            first = ((-int(u[0, 0])) % FOUR) // 900
            u = u[first : first + 16 * ((len(u) - first) // 16)]
            if len(u) < 288:
                continue
            ends = u[15::16, 0] + 900
            for d in (-1, 1):
                H, L, O, C, ok = context(u, d)
                choices = np.ones(len(L) - 17, dtype=bool)
                for j in range(18):
                    choices &= ok[j : len(ok) - 17 + j]
                for j in range(12, 16):
                    choices &= L[j : len(L) - 17 + j] <= L[j + 1 : len(L) - 16 + j]
                choices &= (
                    (L[17:] < L[16:-1])
                    & (C[17:] * 2 >= L[12:-5] + H[16:-1])
                    & (ends[17:] >= lo)
                    & (ends[17:] < hi)
                )
                for first_index in np.nonzero(choices)[0]:
                    i = int(first_index)
                    h, l, o, c = (x[i : i + 18] for x in (H, L, O, C))
                    if not eligible(h[12:17], l[12:17], o[12:17], c[12:17]):
                        continue
                    t = int(ends[i + 17])
                    day = (t + 28800) // 86400 * 86400 - 28800
                    prior = 0
                    if h[:12].max() >= c[16]:
                        what = "box"
                    else:
                        for j in range(6, 12):
                            if c[j] > h[j - 6 : j].max() and min(np.diff(l[j:13])) < 0:
                                prior = t - (17 - j) * FOUR
                                break
                        what = "repeat" if prior else "launch"
                    e = grid(d * h[-1], tick, d)
                    stop = grid(d * l[-1], tick, -d)
                    if min(e, stop) <= 0 or d * (e - stop) < 0.012 * e:
                        continue
                    loc = (c[17] - l[17]) / (h[17] - l[17])
                    byday[day, specs[s]["market"]].append(
                        (t, s, d, what, e, stop, prior, loc)
                    )
    expected = {}
    for (day, market), rows in byday.items():
        leaders = leadership(feed, specs, day, market)
        taken = set()
        for t, s, d, what, e, stop, prior, loc in sorted(rows):
            if s not in leaders or (s, what) in taken:
                continue
            mom, pos, liq, n = leaders[s]
            if n < 8 or 2 * pos > n or d * mom <= 0:
                continue
            taken.add((s, what))
            expected[s, t, what] = (
                d,
                e,
                stop,
                prior,
                mom,
                pos,
                liq,
                n,
                abs(mom) + (n - pos) / (n - 1) + loc,
            )
    return expected


def verify_plan(x, item):
    d, e, stop, prior, mom, pos, liq, n, score = item
    stamp = int(x["initial"])
    require(
        int(x["side"]) == d
        and int(x["pivot"]) == prior
        and int(x["drive"]) == stamp - FOUR
    )
    require(tuple(map(int, (x["rank"], x["liquidity"], x["count"]))) == (pos, liq, n))
    require(int(x["listed"]) == int(x["origin"]) == stamp and x["method"] == "bank")
    for k, v in (
        ("entry", e),
        ("stop", stop),
        ("first_price", e),
        ("score", score),
        ("momentum", mom),
    ):
        close(float(x[k]), v)


def expected_keys(arm, feed, old, extras, lo, hi, m):
    goals = {}
    if arm not in KINDS:
        for r in old:
            s, t = r["s"], int(r["t"])
            if arm in ("avoid", "rotate") and chase(feed[s][0], t, int(r["side"])):
                continue
            goals[s, t] = (
                r["source"],
                int(r["side"]),
                float(r["entry"]),
                float(r["stop"]),
            )
    for (s, t, kind), (d, e, stop, *_) in sorted(extras.items()):
        if not lo <= t < hi:
            continue
        if arm in (kind, "plus_" + kind, "plus_all") or (
            arm == "rotate" and kind == "launch"
        ):
            goals.setdefault((s, t), (kind, d, e, stop))
    for (s, t), (source, d, e, stop) in goals.items():
        submit = t
        if m == "delay":
            b = bars(feed[s][0], t, t + 900)
            if not len(b) or t + 900 >= hi:
                continue
            if b[0, 5] > 0 and (
                d * b[0, 2 if d > 0 else 3] >= d * e
                or d * b[0, 3 if d > 0 else 2] <= d * stop
            ):
                continue
            submit = t + 900
        yield s, submit, source


def main(parent, folder, study, books, dest):
    check()
    dest.mkdir()
    data, specs = tapes(parent, folder)
    data["side24"] = side24(folder / "side24")
    for name in ("original", "outside"):
        data[name] = panel(parent / "raw/baseline", parent / "raw/outside", name)[0]
    data["side21"] = side21(folder / "side21")
    windows = group(study, "windows")
    logs = group(books, "orders")
    solo = group(books, "isolated")
    plans = group(books, "signals")
    seeds = group(study, "signals")
    names = sorted({z["s"] for k, rs in plans.items() if "minute" in k[2] for z in rs})
    minutes = load(
        parent,
        folder / "mcminute",
        data["joint"],
        [SimpleNamespace(s=s, t=0) for s in names],
    )
    decisions = group(books, "decisions")
    trades = group(books, "trades")
    pairs = group(books, "pairs")
    accounts = group(books, "accounts")
    stored = {}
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
            require(
                seq
                == [
                    r | info | {"raw_score": r["score"]}
                    for r in seeds[*key[:3], "bank"]
                ]
            )
        if id(feed) not in stored:
            subset = [
                v[0]
                for k, v in windows.items()
                if k[0] == pool and (pool != "paired" or k[1] == w)
            ]
            lower = min(int(r["lo"]) for r in subset)
            upper = max(int(r["hi"]) for r in subset)
            stored[id(feed)] = candidates(feed, specs, lower, upper)
        left, right = [int(windows[pool, w, m, "bank"][0][k]) for k in ("lo", "hi")]
        more = stored[id(feed)]
        old = seeds[pool, w, "base", "bank"]
        normal = set(expected_keys(arm, feed, old, more, left, right, m))
        applied = {(p["s"], int(p["t"]), p["source"]) for p in seq}
        if normal != applied:
            raise ValueError(
                (
                    key,
                    len(normal),
                    len(applied),
                    sorted(normal - applied)[:2],
                    sorted(applied - normal)[:2],
                )
            )
        for p in seq:
            if p["source"] in KINDS:
                verify_plan(p, more[p["s"], int(p["initial"]), p["source"]])
                counts["new_plans"] += 1
        refs = {
            (r["s"], r["t"], r["source"]): r for r in solo[pool, w, m, "diagnostic"]
        }
        swaps = review_slots(arm, seq, decisions[key], logs[key], refs, specs)
        require(swaps == int(z["replaced"]))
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
        holdout = pool == "side21" and m in ("base", "stress")
        shortfall = sum(
            int(x["profit"]) and float(x["net"]) < float(x["half_net"]) - 1e-8
            for x in trades[key]
        )
        good = (
            arm != "base"
            and not any(
                map(int, (shortfall, z["over"], z["partial_loss"], pair["new_losses"]))
            )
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
        reviews.append(
            {
                **z,
                **pair,
                "major": int(extra),
                "test21": int(holdout),
                "shortfall": shortfall,
                "pass": int(good),
            }
        )
    require(len(reviews) == 1320)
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
