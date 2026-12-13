"""Reconcile the main ledgers independently of the proposed entry timing."""

import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from early83_run import panels
from early83_signal import ARMS, check, choose
from early83_verify import baseline, features, verify_account
from scale81_audit import group, key
from trend70_data import RECENT, START, date
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close
from wave71_rank import DAY


def bootstrap(roll, months, variants=ARMS, entry="drive"):
    rng = np.random.default_rng(83)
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
                if arm == "clock":
                    ref = money
                    refx = x
                low, high = np.percentile(money, [2.5, 97.5])
                dl, dh = np.percentile(money - base, [2.5, 97.5])
                if arm == "guard":
                    ref = money
                    refx = x
                c, d = np.percentile(money - ref, [2.5, 97.5])
                yield {
                    "clock_low": c if arm != "guard" else "",
                    "clock_high": d if arm != "guard" else "",
                    "better": int(sum(x > refx + 1e-8)) if arm != "guard" else "",
                    "worse": int(sum(x < refx - 1e-8)) if arm != "guard" else "",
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


def impact(changes, old, new):
    def indexed(rs):
        return {(r["s"], r["drive"], r["side"]): r for r in rs}

    a, b = indexed(old), indexed(new)
    require(len(a) == len(old) and len(b) == len(new))
    seen = set()
    for r in changes:
        i = r["s"], r["drive"], r["side"]
        require(i not in seen)
        seen.add(i)
        x, y = a.get(i, {}), b.get(i, {})
        v = float(x.get("net", 0))
        z = float(y.get("net", 0))
        for name, val in [("old", v), ("new", z), ("gain", z - v)]:
            close(val, float(r[name]))
        require(r["match"] == ("both" if x and y else "omitted" if x else "added"))
        if x and y:
            close(z - v, float(r["same_size"]) + float(r["resize"]))
        require(
            sum(int(r[f]) for f in ("turned", "fresh", "worse"))
            == int(z < min(0, v) - 1e-8)
            or abs(z) < 1e-7
        )
    require(seen == a.keys() | b.keys())

    def total(f):
        return sum(float(r[f]) for r in changes)

    def via(group):
        return sum(float(r["gain"]) for r in changes if r["match"] == group)

    close(
        total("gain"),
        total("same_size") + total("resize") + via("omitted") + via("added"),
    )
    return {
        "common": sum(r["match"] == "both" for r in changes),
        "earlier": int(total("earlier")),
        "gain": total("gain"),
        "same_size": total("same_size"),
        "resize": total("resize"),
        "omitted": via("omitted"),
        "added": via("added"),
        "worse": int(total("worse")),
        "turned": int(total("turned")),
        "fresh": int(total("fresh")),
    }


def stages(trades, raw, hi):
    groups = defaultdict(list)
    for r in trades:
        h = int(r["hours"])
        if h == 4:
            require(r["finish4"] == "regular")
            continue
        t = int(r["t"])
        end = t + (4 - h) * 3600
        a = raw[r["s"]][0]
        z = a[a[:, 0].searchsorted(end - 14400) : a[:, 0].searchsorted(end)]
        finish = "unknown"
        if len(z) == 16 and end <= hi:
            c = next(x[4] for x in reversed(z) if x[5] > 0)
            finish = (
                "held" if int(r["side"]) * (c - float(r["level"])) > 0 else "failed"
            )
        require(finish == r["finish4"])
        groups[r["m"], h, finish, int(r["start"]) < end].append(r)
    for (m, h, f, early), z in sorted(groups.items()):
        yield {
            "market": m,
            "hour": h,
            "outcome": f,
            "before_close": early,
            "fills": len(z),
            "losses": sum(float(r["net"]) < 0 for r in z),
            "net": sum(float(r["net"]) for r in z),
            "back": sum(float(r["back"]) for r in z),
        }


def main(parent, minutes, source, rolling, dest):
    check()
    baseline(parent, source, rolling)

    def read(name):
        return loadcsv(source / (name + ".csv"))

    acc = {key(r): r for r in read("accounts")}
    fills, journal, months, days = [
        group(read(name)) for name in ("trades", "orders", "months", "days")
    ]
    labels = defaultdict(list)
    for r in read("signals"):
        labels[r["pool"], r["window"]].append(r)
    changes = defaultdict(list)
    for r in read("changes"):
        changes[key(r), r["against"]].append(r)
    dest.mkdir()
    counts = 0
    tabs = defaultdict(list)
    for pool in POOLS:
        for w, raw, data, specs, plans, lo, hi, modes in panels(parent, minutes, pool):
            print(pool, w, flush=True)
            for p, s in zip(plans, labels[pool, w], strict=True):
                require(all(s[k] == str(v) for k, v in asdict(p).items()))
                if p.early:
                    features(p, raw[p.s][0], float(specs[p.s]["tickSz"]))
            chosen = {arm: choose(plans, arm) for arm in ARMS}
            for mode, kw in modes.items():
                refs = []
                for arm in ARMS:
                    i = pool, "drive", w, mode, arm
                    k = {
                        "pool": pool,
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    x = acc[i]
                    z = fills[i]
                    lookup = {(p.s, p.t): p for p in chosen[arm]}
                    require(len(lookup) == len({(p.s, p.drive) for p in chosen[arm]}))
                    verify_account(x, z, journal[i], lookup, specs, data, mode, kw, hi)
                    counts += len(z)
                    close(float(x["net"]), sum(float(r["net"]) for r in months[i]))
                    if i in days:
                        close(float(x["net"]), float(days[i][-1]["equity"]) - 500)
                    rows = list(stages(z, raw, hi))
                    require(sum(r["fills"] for r in rows) == int(x["early"]))
                    close(sum(r["net"] for r in rows), float(x["early_net"]))
                    close(
                        sum(r["net"] for r in rows if r["outcome"] == "failed"),
                        float(x["failed_net"]),
                    )
                    tabs["stages"].extend({**k, **r} for r in rows)
                    for against, ref, before in refs:
                        delta = impact(changes[i, against], before, z)
                        head = dict(**k, against=against)
                        close(delta["gain"], float(x["net"]) - float(ref["net"]))
                        tabs["impact"].append(dict(**head, **delta))
                        if w not in ("full", "recent") or mode not in (
                            "base",
                            "stress",
                        ):
                            continue
                        checks = {
                            "positive": float(x["net"]) > 0,
                            "profit": delta["gain"] >= -1e-8,
                            "dd": float(x["dd"]) <= float(ref["dd"]) + 1e-8,
                            "back": float(x["back"]) <= float(ref["back"]) + 1e-8,
                            "clean": not (
                                delta["worse"] + delta["turned"] + delta["fresh"]
                            ),
                            "protected": int(x["tp_loss"]) == 0,
                            "budget": int(x["over"]) == 0,
                        }
                        tabs["acceptance"].append(
                            dict(**head, **checks, passed=all(checks.values()))
                        )
                    if arm in ("guard", "clock"):
                        refs.append((arm, x, z))
    roll = loadcsv(rolling / "rolling.csv")
    tabs["summary"] = list(bootstrap(roll, months))
    require(
        counts == sum(map(len, fills.values()))
        and len(acc) == 832
        and len(roll) == 28272
        and len(tabs["acceptance"]) == 156
    )
    summary = {
        "signals": sum(map(len, labels.values())),
        "accounts": len(acc),
        "fills": counts,
        "events": sum(map(len, journal.values())),
        "pairs": sum(map(len, changes.values())),
        "rolling": len(roll),
        "gates": len(tabs["acceptance"]),
    }
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    export(dest / "audit.csv", [summary])
    print(summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
