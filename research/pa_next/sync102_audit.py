"""Independent prefix check of synchronized triggers, pricing and account concentration."""

import sys
from collections import defaultdict
from math import ceil
from pathlib import Path
from types import SimpleNamespace

from boost92_review import group
from channel101_data import load as side21
from channel101_minute import load
from climax98_data import load as side24
from compare import export
from edge93_audit import bars
from pause95_review import major, matched
from quality97_prepare import tapes
from sync102_data import load as third
from sync102_limit import EXTRA, confirm
from sync102_signal import check
from trend70_data import date
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def history(r, tape):
    # Use fills as immutable state transitions. No access to the strategy's latest-bar cache.
    a, f = tape
    d, begin, end, part = [int(r[k]) for k in ("side", "start", "end", "part")]
    e, stop, u, x = [float(r[k]) for k in ("fill", "stop", "u", "partial")]
    step = 60 if "minute" in r["mode"] else 900
    fee = 0.0019 if "stress" in r["mode"] else 0.0014
    grid = bars(a, begin, end)
    rates = bars(f, begin + 1, end)
    flow = []
    for t, rate in rates:
        i = int(grid[:, 0].searchsorted(t)) - 1
        while i >= 0 and grid[i, 5] <= 0:
            i -= 1
        require(i >= 0)
        flow.append(
            (int(t), d * rate * grid[i, 4] * u * (0.5 if part and part <= t else 1.0))
        )
    close(sum(k[1] for k in flow), float(r["funding"]))
    prev = None
    items = {}
    left = (begin // 900 + 2) * 900
    for ts in range(left, end, 900):
        z = bars(grid, ts - 900, ts)
        if len(z) * step != 900 or z[-1, 5] <= 0:
            prev = None
            continue
        v = z[z[:, 5] > 0]
        last = float(v[-1, 4])
        bad = prev is not None and d * last < prev
        prev = d * (min(v[:, 3]) if d > 0 else max(v[:, 2]))
        halved = bool(part and part <= ts)
        qty = u * 0.5 if halved else u
        paid = float(r["half_net"]) if halved else 0.0
        value = last if not halved else (last + x) / 2
        cost = sum(c for t, c in flow if t < ts)
        mark = u * (d * (value - e) - fee * (value + e)) - cost
        items[ts] = (
            r["m"],
            bool(mark >= 0.5 * u * abs(e - stop)),
            bool(bad),
            mark,
            last,
            paid,
            qty,
        )
    return items


def verify(arm, trades, events, data, specs, cache):
    if arm in ("base", "pairs"):
        require(not events)
        return
    ticks = defaultdict(dict)
    index = {}
    for r in trades:
        k = (r["s"], int(r["start"]))
        require(k not in index)
        index[k] = r
        tag = tuple(
            r[x]
            for x in (
                "pool",
                "window",
                "mode",
                "s",
                "start",
                "end",
                "side",
                "fill",
                "stop",
                "u",
                "part",
                "partial",
                "funding",
                "half_net",
            )
        )
        if tag not in cache:
            cache[tag] = history(r, data[k[0]])
        for ts, state in cache[tag].items():
            ticks[ts][k] = state
    logs = {(int(x["at"]), (x["s"], int(x["start"]))): x for x in events}
    require(len(logs) == len(events))
    pushed = {}
    floors = {}
    for ts, states in sorted(ticks.items()):
        reverse = defaultdict(set)
        for k, (market, rich, bad, *_) in states.items():
            if rich and (
                arm == "own"
                or any(
                    other != k and v[0] == market and v[1]
                    for other, v in states.items()
                )
            ):
                pushed[k] = ts
            if bad and k in pushed and ts - pushed[k] <= 14400:
                reverse[market].add(k[0])
        for k, (market, _, bad, mark, last, paid, qty) in states.items():
            if k not in pushed or ts - pushed[k] > 14400:
                continue
            if arm == "drive":
                if ts != pushed[k]:
                    continue
            elif (
                not bad
                or (arm == "runner" and paid <= 1e-8)
                or (arm in ("together", *EXTRA) and len(reverse[market]) < 2)
                or (arm in ("mature", "stage") and ts - k[1] < 14400)
            ):
                continue
            ev = logs.pop((ts, k))
            r = index[k]
            require(int(ev["push"]) == pushed[k] and int(ev["adverse"]) == bad)
            require(set(ev["together"].split()) == reverse[market])
            close(float(ev["mark"]), mark)
            close(float(ev["paid"]), paid)
            close(float(ev["qty"]), qty)
            d = int(r["side"])
            tick = float(specs[k[0]]["tickSz"])
            stress = "stress" in r["mode"]
            fee = 0.0019 if stress else 0.0014
            slip = 1 - d * (0.0005 if stress else 0)
            old = float(ev["old"])
            price = float(ev["wanted"])
            require(d * (old - floors.get(k, float(r["stop"]))) >= -1e-10)
            floors[k] = old
            require(d * (float(r["floor"]) - old) >= -1e-10)
            val = mark + (old * slip - last) * qty * (d - fee)
            if ev["action"] == "due":
                close(old, price)
                continue
            be = int(r["be"])
            target = 0.5 * mark
            if arm in ("gentle", "stage") and (not be or ts < be):
                target = float(r["u"]) * float(r["fill"]) / 10000
            if mark <= 1e-8 or val >= target - 1e-10:
                require(ev["action"] == ("red" if mark <= 1e-8 else "ahead"))
                close(old, price)
                continue
            want = (last - (mark - target) / (qty * (d - fee))) / slip
            close(price, d * ceil(d * want / tick - 1e-7) * tick)
            if price <= 0 or d * (last - price) < tick * (1 - 1e-7):
                require(ev["action"] == "room")
                continue
            require(ev["action"] == "raised" and d * (price - old) > 0)
            require(d * (float(r["floor"]) - price) >= -1e-10)
            floors[k] = price
    require(not logs)


def batches(ts):
    agg = defaultdict(float)
    for r in ts:
        agg[date(int(r["start"]))] += float(r["net"])
    return sorted(agg.items(), key=lambda t: (-t[1], t[0]))


def strict(r, ref, p):
    return int(
        float(r["net"]) > 0
        and float(r["change_net"]) > 1e-8
        and float(r["ex2"]) > 0
        and float(r["ex2"]) >= float(ref["ex2"]) - 1e-8
        and float(r["change_dd"]) <= 1e-8
        and float(r["change_back"]) <= 1e-8
        and float(r["change_worst"]) >= -1e-8
        and int(r["positive_loss"]) <= int(ref["positive_loss"])
        and all(not int(r[k]) for k in ("over", "partial_loss", "shortfall"))
        and not int(p["new_losses"])
        and not int(p["worse"])
    )


def main(parent, folder, study, books, dest):
    check()
    confirm()
    data, specs = tapes(parent, folder)
    data["side24"] = side24(folder / "side24")
    data["side21"] = side21(folder / "side21")
    data["third23"] = third(folder / "third23")
    for name in ("original", "outside"):
        data[name] = panel(parent / "raw/baseline", parent / "raw/outside", name)[0]
    plans = group(books, "eligibility")
    seeds = group(study, "signals")
    ds = group(books, "decisions")
    logs = group(books, "orders")
    accounts = group(books, "accounts")
    trades = group(books, "trades")
    pairs = group(books, "pairs")
    guards = group(books, "guards")
    names = sorted({z["s"] for k, rs in plans.items() if "minute" in k[2] for z in rs})
    minutes = load(
        parent,
        folder / "mcminute",
        data["joint"],
        [SimpleNamespace(s=s, t=0) for s in names],
    )
    cache = {}
    reviews = []
    dates = []
    changes = []
    clusters = []
    for key, rows in accounts.items():
        p, w, m, arm = key
        info = dict(zip(("pool", "window", "mode", "arm"), key))
        ref = (*key[:3], "base")
        z = rows[0]
        ctrl = accounts[ref][0]
        pair = pairs[key][0]
        seq = plans[ref]
        if arm == "base":
            original = seeds[(*key[:3], "bank")]
            require(len(seq) == len(original))
            for r, r0 in zip(seq, original, strict=True):
                require(
                    all(
                        r[k] == r0[k]
                        for k in (
                            "s",
                            "t",
                            "side",
                            "source",
                            "entry",
                            "stop",
                            "score",
                            "initial",
                        )
                    )
                )
                same = {
                    x["s"]
                    for x in original
                    if x["m"] == r["m"] and 0 <= int(r["t"]) - int(x["t"]) <= 14400
                } - {r["s"]}
                require(set(r["contacts"].split()) == same)
        eligible = {
            (r["s"], r["t"]): r
            for r in seq
            if arm not in ("pairs", "blend") or r["contacts"]
        }
        if arm in EXTRA:
            allowed = {
                (x["s"], x["t"]): x for x in ds[ref] if x["verdict"] == "pending"
            }
            eligible = {k: v for k, v in eligible.items() if k in allowed}
            sizes = {
                (x["s"], x["decision"]): float(x["risk"])
                for x in logs[ref]
                if x["action"] == "pending"
            }
            require(set(sizes) == set(eligible))
            for x in logs[key]:
                if x["action"] == "pending":
                    idx = x["s"], x["decision"]
                    require(
                        float(x["risk"]) <= sizes[idx] + 1e-10
                        and float(x["base"]) <= float(allowed[idx]["base"]) + 1e-10
                    )
        require(set(eligible) == {(r["s"], r["t"]) for r in ds[key]})
        ts = trades[key]
        tape = minutes if "minute" in m else data[w if p == "paired" else p]
        verify(arm, ts, guards[key], tape, specs, cache)
        require(
            int(z["attempts"]) == len(guards[key])
            and int(z["raised"]) == sum(x["action"] == "raised" for x in guards[key])
        )
        byday = batches(ts)
        top = {t for t, v in batches(trades[ref])[:2]}
        remainder = sum(v for t, v in byday if t not in top)
        close(float(z["ex2"]), sum(v for t, v in byday[2:]))
        base_clusters = defaultdict(list)
        for r in ts:
            tag = eligible[r["s"], r["t"]]
            base_clusters[r["m"], int(bool(tag["contacts"]))].append(r)
        for (market, seen), vs in sorted(base_clusters.items()):
            clusters.append(
                info
                | dict(
                    market=market,
                    other=seen,
                    n=len(vs),
                    net=sum(float(z1["net"]) for z1 in vs),
                    outside=sum(
                        float(z1["net"])
                        for z1 in vs
                        if date(int(z1["start"])) not in top
                    ),
                )
            )
        for i, (t, v) in enumerate(byday, 1):
            dates.append(info | dict(date=t, net=v, rank=i, base_top=int(t in top)))
        a, b = matched(trades[ref]), matched(ts)
        for k in sorted(a.keys() | b.keys()):
            x = a.get(k)
            y = b.get(k)
            r = x or y
            before = float(x["net"]) if x else 0.0
            after = float(y["net"]) if y else 0.0
            if x and y and abs(after - before) < 1e-9 and x["end"] == y["end"]:
                continue
            t = date(int(r["start"]))
            changes.append(
                info
                | dict(
                    s=r["s"],
                    market=r["m"],
                    start=r["start"],
                    date=t,
                    base_top=int(t in top),
                    kind="both" if x and y else "gone" if x else "added",
                    before=before,
                    after=after,
                    delta=after - before,
                    old_end=x["end"] if x else "",
                    new_end=y["end"] if y else "",
                )
            )
        focus = major(p, w, m) or (
            p in ("side21", "side23", "side24") and m in ("base", "stress")
        )
        transfer = p == "third23" and m in ("base", "stress")
        reviews.append(
            z
            | pair
            | dict(
                major=int(focus),
                external=int(transfer),
                fixed_ex2=remainder,
                change_ex2=float(z["ex2"]) - float(ctrl["ex2"]),
                test=strict(z, ctrl, pair),
            )
        )
    require(len(reviews) == 1692)
    dest.mkdir()
    for name, rs in (
        ("review", reviews),
        ("dates", dates),
        ("changes", changes),
        ("groups", clusters),
    ):
        export(dest / (name + ".csv"), rs)
    print(
        "accounts, fills, guards, cached paths",
        len(reviews),
        sum(map(len, trades.values())),
        sum(map(len, guards.values())),
        len(cache),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
