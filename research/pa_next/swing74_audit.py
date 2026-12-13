"""Reconstruct setup geometry, all event and cash ledgers and prior results independently."""

import sys
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import group, key, test_phase
from swing74_data import EXTRA, sets
from swing74_entry import ARMS, BAR, FOUR, variants
from verify_minute import require
from wave71_audit import close, ledger, orders


def validate(p, series, tick):
    t = p.origin
    d = p.side
    j = series[:, 0].searchsorted(t)
    z = series[j - 16 : j + 16]
    lo = d * z[:, 3 if d > 0 else 2]
    hi = d * z[:, 2 if d > 0 else 3]
    o = d * z[:, 1]
    c = d * z[:, 4]
    strong = (c > o) & (2 * c >= lo + hi)

    def bounds(i, e):
        # all boundaries in signed long coordinates, rounded outward
        return round(
            min(
                floor(lo[i] / tick + 1e-7) - 1, floor((d * e - e * 0.012) / tick + 1e-7)
            )
            * tick,
            12,
        )

    from dataclasses import fields

    from follow73_data import Breakout

    raw = Breakout(**{k.name: getattr(p, k.name) for k in fields(Breakout)})
    got = variants(raw, series, tick)
    for arm, r in got.items():
        end = series[:, 0].searchsorted(r.t)
        require(variants(raw, series[:end], tick)[arm] == r)
        require(r.identity == p.identity and r.entry > 0 and r.stop > 0)
    k = int(lo[:16].argmin())
    close(d * got["signal"].stop, bounds(k, p.entry))
    candidates = []
    if np.all(z[:16, 5] > 0):
        for i in range(2, 14):
            if (
                lo[:i].min() >= lo[i]
                or lo[i - 2 : i].min() <= lo[i]
                or lo[i + 1 : 16].min() <= lo[i]
            ):
                continue
            if np.any(strong[i + 1 : 16] & (c[i + 1 : 16] > hi[i - 2 : i + 1].max())):
                candidates.append(i)
    if candidates:
        k = candidates[-1]
        close(d * got["pivot"].stop, bounds(k, p.entry))
        require(got["pivot"].anchor == int(z[k, 0]))
    else:
        require(got["pivot"] == got["ref"])
    expected = False
    if z[15, 5] > 0:
        for i in range(17, len(z)):
            if (
                np.any(z[16 : i + 1, 5] <= 0)
                or lo[16 : i + 1].min() <= d * p.stop
                or z[i, 0] != t + (i - 16) * BAR
            ):
                break
            legs = np.where(lo[16:i] < lo[15 : i - 1])[0]
            if len(legs) == 0 or not strong[i] or c[i] <= max(d * p.level, hi[i - 1]):
                continue
            start = 16 + int(legs[0])
            k = start + int(lo[start : i + 1].argmin())
            trigger = d * round((ceil(hi[i] / tick - 1e-7) + 1) * tick, 12)
            stop = bounds(k, trigger)
            if (
                d * (trigger - p.entry) > 1e-10
                or trigger <= 0
                or stop * d <= 0
                or stop < d * p.stop - 1e-10
                or d * trigger - stop > p.R + 1e-10
            ):
                break
            expected = True
            for arm in ("wait", "wait_wide", "gate", "gate_wide"):
                q = got[arm]
                require(q.t == int(z[i, 0]) + BAR and q.anchor == int(z[k, 0]))
                close(q.entry, p.entry if arm.startswith("gate") else trigger)
                close(
                    d * q.stop,
                    d * p.stop if arm.endswith("wide") else bounds(k, q.entry),
                )
            break
    require(len(got) == (7 if expected else 3))
    return got


def freeze(root, study, rolling):
    for path, name in [(study, "accounts"), (study, "trades"), (rolling, "rolling")]:
        prior = loadcsv(
            root / ("accounts" if path == study else "windows") / (name + ".csv")
        )
        old = [dict(z, arm="ref") for z in prior if z["arm"] == "extend"]
        new = [
            z
            for z in loadcsv(path / (name + ".csv"))
            if z["arm"] == "ref" and z.get("window", "") not in EXTRA
        ]
        align(old, new)


def summary(rows, monthly):
    rng = np.random.default_rng(74)
    slots = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    for mode in ("base", "stress"):
        series = {}
        for arm in ARMS:
            z = [r for r in rows if r["arm"] == arm and r["mode"] == mode]
            require(len(z) == 589 and max(int(r["slots"]) for r in z) <= 5)
            require(all(int(r["extended"]) == int(r["eligible"]) for r in z))
            x = np.array([float(r["pct"]) for r in z])
            v = monthly["full", mode, arm]
            require(
                len(v) == 23
                and v[0]["month"] == "2025-02"
                and v[-1]["month"] == "2026-12"
            )
            m = series[arm] = np.array([float(r["net"]) for r in v[:-1]])
            money = m[slots].sum(axis=1)
            change = (m - series["ref"])[slots].sum(axis=1)
            low, high = np.percentile(money, [2.5, 97.5])
            dl, dh = np.percentile(change, [2.5, 97.5])
            yield {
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


def main(root, extra, study, rolling, out):
    freeze(root, study, rolling)
    book = loadcsv(study / "accounts.csv")
    summary_rows = {key(z): z for z in book}
    fills = loadcsv(study / "trades.csv")
    events = loadcsv(study / "orders.csv")
    pairs = loadcsv(study / "pairs.csv")
    days = group(loadcsv(study / "days.csv"))
    months = group(loadcsv(study / "months.csv"))
    windows = loadcsv(rolling / "rolling.csv")
    require(
        len(windows)
        == len({(r["mode"], r["arm"], r["start"]) for r in windows})
        == 589 * 2 * len(ARMS)
    )
    trades, log = group(fills), group(events)
    totals = defaultdict(list)
    for r in pairs:
        totals[key(r), r["against"]].append(r)
    for r in loadcsv(study / "impact.csv"):
        w, m, k = key(r)
        compare = r["against"]
        a = summary_rows[w, m, compare]
        b = summary_rows[w, m, k]
        batch = totals[key(r), compare]
        require(
            int(r["common"]) + int(r["omitted"]) == int(a["fills"])
            and int(r["common"]) + int(r["added"]) == int(b["fills"])
        )
        close(float(r["gain"]), float(b["net"]) - float(a["net"]))
        close(float(r["gain"]), sum(float(v["new"]) - float(v["old"]) for v in batch))
        for state in ("common", "omitted", "added"):
            close(
                float(r[state + "_net"]),
                sum(float(v["diff"]) for v in batch if v["group"] == state),
            )
    n = 0
    for w, cases, data, specs, lo, hi, modes, source in sets(root, extra):
        index = {arm: {p.identity: p for p in cases[arm]} for arm in ARMS}
        if w not in ("early", "later", "recent", "common"):
            for p in cases["ref"]:
                got = validate(p, source[p.s][0], float(specs[p.s]["tickSz"]))
                for arm in ARMS:
                    require(got.get(arm) == index[arm].get(p.identity))
                n += 1
        for mode, kw in modes.items():
            for arm in ARMS:
                k = w, mode, arm
                x = summary_rows[k]
                z = trades[k]
                orders(log[k], len(z))
                require(int(x["fills"]) == len(z))
                close(float(x["net"]), sum(float(v["net"]) for v in z))
                close(float(x["net"]), sum(float(v["net"]) for v in months[k]))
                if k in days:
                    close(float(x["net"]), float(days[k][-1]["equity"]) - 500)
                for r in z:
                    p = index[arm][r["s"], int(r["origin"]), int(r["side"])]
                    require(
                        int(r["t"]) == p.t
                        and lo <= p.origin <= p.t
                        and p.t + kw.get("delay", 0)
                        <= int(r["start"])
                        < p.origin + 2 * FOUR
                        and int(r["end"]) <= hi
                    )
                    close(float(r["entry"]), p.entry)
                    close(float(r["stop"]), p.stop)
                    require(int(r["anchor"]) == p.anchor)
                    ledger(r, specs[p.s], data[p.s], mode)
                    test_phase(dict(r, arm="extend"), data[p.s], mode)
    out.mkdir()
    export(out / "summary.csv", list(summary(windows, months)))
    counts = {
        "signals": n,
        "accounts": len(book),
        "fills": len(fills),
        "orders": len(events),
        "pairs": len(pairs),
        "rolling": len(windows),
    }
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
