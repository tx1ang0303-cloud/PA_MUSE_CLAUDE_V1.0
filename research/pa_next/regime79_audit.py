"""Second implementation of classification, old-run equality and chronological audits."""

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from entry78_audit import (
    candidates,
    independent_times,
    placebo,
    verify_orders,
    verify_pairs,
)
from entry78_reserve_audit import permits
from floor72_audit import align
from follow73_audit import test_phase
from regime79_capture import capture
from regime79_panel import panels
from regime79_signal import ARMS, STATES, check
from retain76_audit import observe
from trend70_data import RECENT, START, date
from value75_audit import independent
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY


def key(r):
    return tuple(r[k] for k in ("route", "pool", "entry_rule", "window", "mode", "arm"))


def group(rows):
    result = defaultdict(list)
    for r in rows:
        result[key(r)].append(r)
    return result


def match(control, study, roll):
    def rows(folder, file, route):
        with (folder / (file + ".csv")).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (
                    r.get("route", route) == route
                    and r["arm"] in ("guard", "first")
                    and not r.get("window", "").startswith("tail_")
                ):
                    yield r

    def sortkey(r):
        return tuple(
            r.get(k, "")
            for k in (
                "pool",
                "entry_rule",
                "window",
                "mode",
                "arm",
                "start",
                "s",
                "origin",
                "side",
            )
        )

    for route in ("free", "reserved"):
        for file in ("accounts", "trades", "rolling"):
            prev = control / (
                "reserved"
                if route == "reserved"
                else ("rolling" if file == "rolling" else "accounts")
            )
            a = sorted(rows(prev, file, route), key=sortkey)
            b = sorted(
                rows(roll if file == "rolling" else study, file, route), key=sortkey
            )
            require(len(a) > 0)
            align(a, b)


def rebuild(p, a, sig):
    end = a[:, 0].searchsorted(p.origin)
    raw = a[end - 304 : end]
    require(np.array_equal(raw[:, 0], np.arange(p.origin - 273600, p.origin, 900)))
    d = p.side
    high, low = (2, 3) if d > 0 else (3, 2)
    candles = []
    for block in np.split(raw, 19):
        # A stale carried price is not a trade. An empty block fails the reliability gate.
        b = block[block[:, 5] > 0]
        if not len(b):
            b = block[:1]
        candles.append(
            (
                d * b[0, 1],
                max(d * b[:, high]),
                min(d * b[:, low]),
                d * b[-1, 4],
                max(b[:, 5]),
            )
        )
    prev = candles[-7:-1]
    progress = all(
        f(y[i] for y in prev[-3:]) > f(y[i] for y in prev[:3])
        for i, f in ((1, max), (2, min))
    )
    bodies = sum(int(y[3] > y[0]) for y in prev)
    separate = 0
    for a1, a2 in itertools.pairwise(prev):
        width = min(x[1] - x[2] for x in (a1, a2))
        if width > 0 and min(a1[1], a2[1]) - max(a1[2], a2[2]) < width / 2:
            separate += 1
    gap = any(
        x[1] < z[2] and y[0] < y[3]
        for x, y, z in zip(candles[-6:], candles[-5:], candles[-4:])
    )
    o, h, l, c, _ = candles[-1]
    width = h - l
    normal = np.median([b[1] - b[2] for b in candles[:-1]])
    impulse = (h - c) <= width / 4 and c - o >= width / 2
    votes = sum(map(int, [progress, bodies >= 4, separate >= 3, gap, impulse]))
    fade = all(d * raw[-1, 4] < q for q in (d * raw[-1, 1], d * raw[-2, low]))
    reliable = all(y[-1] > 0 for y in candles) and raw[-1, 5] > 0 and raw[-2, 5] > 0
    state = ("balance", "balance", "ordinary", "ordinary", "strong", "strong")[votes]
    if p.pushes > 1 and width / 2 >= normal and (fade or 3 * (h - c) >= width):
        state = "rejection"
    if not reliable:
        state = "unknown"
    require(
        sig["regime"] == state
        and (votes, bodies, separate, p.side, p.pushes)
        == tuple(int(sig[k]) for k in ("votes", "bodies", "separate", "side", "pushes"))
    )
    for k, v in {
        "progress": progress,
        "gap": gap,
        "impulse": impulse,
        "fade": fade,
        "reliable": reliable,
    }.items():
        require(sig[k] == str(bool(v)))
    for k, v in {
        "multiple": width / normal if normal > 0 else -1,
        "wick": (h - c) / width,
        "level": p.level,
        "stop": p.stop,
        "entry": p.entry,
    }.items():
        close(float(sig[k]), v)
    original, pivot = independent_times(p, a)
    require(original.get("test", 0) == int(sig["raw_test"]))
    mapping = {
        "strong": ("guard", "guard", "guard", "first"),
        "ordinary": ("guard", "guard", "first", "guard"),
        "balance": ("guard", "test", "test", "test"),
    }
    times, anchors = {}, {}
    names = ("guard", "first", *mapping.get(state, ("",) * 4))
    for arm, old in zip(ARMS, names, strict=True):
        if old in original:
            times[arm] = original[old]
            anchors[arm] = pivot.get(old, 0)
        require(int(sig[arm]) == times.get(arm, 0))
    return times, anchors


def bootstrap(roll, months, variants=ARMS, entry="drive"):
    rng = np.random.default_rng(79)
    ii = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    expect = [date(s) for s in range(START, RECENT + 1, DAY)]
    for sample in POOLS:
        for mode in ("base", "stress"):
            for arm in variants:
                z = [
                    r
                    for r in roll
                    if (r["pool"], r["mode"], r["arm"]) == (sample, mode, arm)
                ]
                require(
                    [r["start"] for r in z] == expect
                    and len(z) == 589
                    and max(int(r["slots"]) for r in z) <= 5
                )
                require(all(int(r["extended"]) == int(r["eligible"]) for r in z))
                x = np.array([float(r["pct"]) for r in z])
                series = months[sample, entry, "full", mode, arm]
                require(
                    len(series) == 23
                    and series[0]["month"] == "2025-02"
                    and series[-1]["month"] == "2026-12"
                )
                m = np.array([float(r["net"]) for r in series[:-1]])
                money = m[ii].sum(axis=1)
                if arm == "guard":
                    base = money
                low, high = np.percentile(money, [2.5, 97.5])
                dl, dh = np.percentile(money - base, [2.5, 97.5])
                yield {
                    "pool": sample,
                    "mode": mode,
                    "arm": arm,
                    "positive": int(sum(x > 0)),
                    "median": np.median(x),
                    "minimum": min(x),
                    "start": z[x.argmin()]["start"],
                    "last": z[x.argmin()]["last"],
                    "max_dd": max(float(r["dd"]) for r in z),
                    "over": max(int(r["over"]) for r in z),
                    "months": int(sum(m > 0)),
                    "med_month": np.median(m),
                    "low_month": min(m),
                    "top_month": max(m),
                    "total": sum(m),
                    "low": low,
                    "high": high,
                    "delta_low": dl,
                    "delta_high": dh,
                }


def breakdown(row, signals, pairs):
    groups = defaultdict(list)
    for r in pairs:
        if r["group"] == "added":
            continue
        sig = signals[row["pool"], row["window"], r["s"], int(r["origin"])]
        for market in (sig["market"], "all"):
            groups[market, sig["regime"]].append(r)
    for market in ("all", "crypto", "stock"):
        for state in STATES:
            z = groups[market, state]
            skipped = [float(r["old"]) for r in z if not int(r["retained"])]
            kept = [float(r["old"]) for r in z if int(r["retained"])]
            avoid = -sum(min(0, v) for v in skipped)
            forgone = sum(max(0, v) for v in skipped)
            yield dict(
                row,
                market=market,
                state=state,
                fills=len(z),
                net=sum(kept) + sum(skipped),
                retained=len(kept),
                kept=sum(kept),
                blocked=len(skipped),
                avoided=avoid,
                forgone=forgone,
                delta=avoid - forgone,
            )


def subset(log, guard_log, scheduled, z, before):
    duration = permits(guard_log)
    for r in log:
        if r["action"] == "pending":
            p = scheduled[r["s"], int(r["decision"])][0]
            left, right = duration[r["s"], p.origin]
            require(left <= int(r["t"]) < right)
    old = {(t["s"], t["origin"], t["side"]): t for t in before}
    for t in z:
        u = old.pop((t["s"], t["origin"], t["side"]))
        require(all(t[a] == u[a] for a in t if a not in ("t", "anchor", "arm")))


def main(base, control, fresh, study, roll, out):
    check()
    match(control, study, roll)
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades, events, month, days, pairs = [
        group(loadcsv(study / (name + ".csv")))
        for name in ("trades", "orders", "months", "days", "pairs")
    ]
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    signals = {
        (r["pool"], r["window"], r["s"], int(r["origin"])): r
        for r in loadcsv(study / "signals.csv")
    }
    rolling = loadcsv(roll / "rolling.csv")
    require(len(raw) == len(accounts) == 1872 and len(rolling) == 42408)
    rng = np.random.default_rng(79)
    checked = n = 0
    gates = []
    diagnostics = []
    strata_rows = []
    for pool in POOLS:
        for w, ps, original, data, specs, lo, hi, modes in panels(
            base / "baseline", base / "outside", fresh, pool
        ):
            print(pool, w, flush=True)
            records = []
            for p in ps:
                if not lo <= p.origin < hi:
                    continue
                a = original[p.s][0]
                sig = signals[pool, w, p.s, p.origin]
                times, anchors = rebuild(p, a, sig)
                records.append((p, times, anchors))
                if "minute" not in modes:
                    if w not in ("early", "later", "recent", "common"):
                        independent(p, a, float(specs[p.s]["tickSz"]))
                    checked += 1
            for entry in ("drive", "ref"):
                chosen = [x for x in records if entry == "ref" or x[0].pushes >= 2]
                for mode, kw in modes.items():
                    delay = kw.get("delay", 0)
                    for route in (
                        ("free", "reserved") if entry == "drive" else ("free",)
                    ):
                        before = trades[route, pool, entry, w, mode, "guard"]
                        for arm in ARMS:
                            k = route, pool, entry, w, mode, arm
                            acct = accounts[k]
                            z = trades[k]
                            scheduled = candidates(chosen, original, arm, delay, hi)
                            require(
                                (
                                    route == "reserved"
                                    and arm != "guard"
                                    or len(scheduled) == int(acct["candidates"])
                                )
                                and len(z) == int(acct["fills"])
                            )
                            if route == "reserved" and arm != "guard":
                                subset(
                                    events[k],
                                    events[k[:-1] + ("guard",)],
                                    scheduled,
                                    z,
                                    before,
                                )
                            require(int(acct["slots"]) <= 5)
                            orders(events[k], len(z))
                            verify_orders(
                                events[k],
                                scheduled,
                                delay,
                                original,
                                arm,
                                kw.get("bar", 900),
                            )
                            close(float(acct["net"]), sum(float(r["net"]) for r in z))
                            close(
                                float(acct["net"]),
                                sum(float(r["net"]) for r in month[k]),
                            )
                            close(
                                float(acct["ex3"]),
                                float(acct["net"])
                                - sum(
                                    sorted(
                                        [max(0.0, float(r["net"])) for r in z],
                                        reverse=True,
                                    )[:3]
                                ),
                            )
                            if days[k]:
                                close(
                                    float(acct["net"]),
                                    float(days[k][-1]["equity"]) - 500,
                                )
                            for r in z:
                                p, anchor = scheduled[r["s"], int(r["t"])]
                                require(
                                    p.origin == int(r["origin"])
                                    and anchor == int(r["anchor"])
                                    and int(r["t"]) + delay
                                    <= int(r["start"])
                                    < p.origin + 28800
                                )
                                close(p.entry, float(r["entry"]))
                                close(p.stop, float(r["stop"]))
                                ledger(r, specs[p.s], data[p.s], mode)
                                test_phase(dict(r, arm="extend"), data[p.s], mode)
                                observe(r, data[p.s], mode)
                                n += 1
                            if arm == "guard":
                                original_book = acct
                                continue
                            y = impact[k]
                            strata = verify_pairs(
                                k, before, z, pairs[k], y, scheduled, original, delay
                            )
                            if route == "free":
                                sample = {
                                    "pool": pool,
                                    "entry_rule": entry,
                                    "window": w,
                                    "mode": mode,
                                    "arm": arm,
                                }
                                parts = list(breakdown(sample, signals, pairs[k]))
                                close(
                                    sum(
                                        r["delta"]
                                        for r in parts
                                        if r["market"] == "all"
                                    ),
                                    float(y["fixed_gain"]),
                                )
                                strata_rows.extend(parts)
                            if w in ("full", "recent") and mode in ("base", "stress"):
                                row = {
                                    "route": route,
                                    "pool": pool,
                                    "entry_rule": entry,
                                    "window": w,
                                    "mode": mode,
                                    "arm": arm,
                                }
                                comparison = placebo(strata, rng)
                                close(
                                    comparison["actual"],
                                    float(original_book["net"])
                                    + float(y["fixed_gain"]),
                                )
                                diagnostics.append(dict(row, **comparison))
                                tests = {
                                    "positive": float(acct["net"]) > 0,
                                    "profit": float(y["gain"]) >= -1e-8,
                                    "dd": float(acct["dd"])
                                    <= float(original_book["dd"]) + 1.0e-8,
                                    "back": float(acct["back"])
                                    <= float(original_book["back"]) + 1.0e-8,
                                    "worse": int(y["worse"]) == 0,
                                    "extra": int(y["new_loss"]) == 0,
                                    "protected": int(acct["tp_loss"]) == 0,
                                    "budget": int(acct["over"]) == 0,
                                }
                                gates.append(
                                    dict(row, **tests, passed=all(tests.values()))
                                )
    require(
        checked == len(signals)
        and n == sum(map(len, trades.values()))
        and len(gates) == 180
    )
    out.mkdir()
    capture(accounts, trades, out)
    summary = []
    for route in ("free", "reserved"):
        summary.extend(
            dict(route=route, **x)
            for x in bootstrap(
                [r for r in rolling if r["route"] == route],
                {k[1:]: v for k, v in month.items() if k[0] == route},
            )
        )
    export(out / "summary.csv", summary)
    export(out / "states.csv", strata_rows)
    export(out / "acceptance.csv", gates)
    export(out / "placebo.csv", diagnostics)
    counts = {
        "signals": checked,
        "accounts": len(accounts),
        "fills": n,
        "events": sum(map(len, events.values())),
        "pairs": sum(map(len, pairs.values())),
        "rolling": len(rolling),
        "gates": len(gates),
    }
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
