"""Verify fills and reprice intratrade closes and next-open opportunities independently."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_run import universes
from floor72_trade import EPS, POLICIES
from verify_minute import require
from wave71_audit import close, ledger, orders


def reprice(z, data):
    a, f = data
    start = int(z["start"])
    end = int(z["end"])
    part = int(z["part"])
    mode = z["mode"]
    width = 60 if "minute" in mode else 900
    fee = 0.0019 if "stress" in mode else 0.0014
    slip = 0.0005 if "stress" in mode else 0
    d = int(z["side"])
    u = float(z["u"])
    e = float(z["fill"])
    rows = a[a[:, 0].searchsorted(start) : a[:, 0].searchsorted(end)]
    rows = rows[rows[:, 5] > 0]
    t = rows[:, 0]
    require(len(t) > 0 and t[0] == start)
    # Accrue each funding event on units carried into that bar.
    charges = np.zeros(len(t) + 1)
    for stamp, rate in f[
        f[:, 0].searchsorted(start, side="right") : f[:, 0].searchsorted(end)
    ]:
        j = t.searchsorted(stamp)
        charges[j] += (
            rate * d * u * rows[j - 1, 4] * (0.5 if part and stamp >= part else 1.0)
        )
    cum = charges.cumsum()

    def liquid(price, ts, carry):
        q = np.where((part > 0) & (ts >= part), 0.5, 0.0)
        avg = price * (1 - q) + float(z["partial"]) * q
        return u * (d * (avg - e) - fee * (e + avg)) - carry

    values = liquid(rows[:, 4], t + width, cum[:-1])
    keep = t + width < end
    cp = max(0.0, values[keep].max(initial=0.0))
    close(cp, float(z["closed_peak"]))
    positive = np.flatnonzero((values > EPS) & keep)
    active = positive[positive + 1 < len(t)]
    first = int(t[positive[0]] + width) if len(positive) else 0
    require(first == int(z["positive_at"]))
    if len(active):
        ii = active + 1
        opening = liquid(rows[ii, 1] * (1 - d * slip), t[ii], cum[ii])
        close(opening[0], float(z["first_open"]))
        close(max(0.0, opening.max()), float(z["post_open"]))
        require(t[ii[0]] == int(z["first_quote"]))
    else:
        require(
            float(z["post_open"])
            == float(z["first_open"])
            == int(z["first_quote"])
            == 0
        )
    require(int(z["flip"]) == int(float(z["peak"]) > EPS and float(z["net"]) < -EPS))
    require(int(z["close_flip"]) == int(cp > EPS and float(z["net"]) < -EPS))


def key(z):
    return z["window"], z["mode"], z["policy"]


def group(rows):
    d = defaultdict(list)
    for z in rows:
        d[key(z)].append(z)
    return d


def align(a, b):
    require(len(a) == len(b))
    for x, y in zip(a, b, strict=True):
        for k, v in x.items():
            if v == y[k]:
                continue
            close(float(v), float(y[k]))


def check_next(z, a):
    due = int(z["due"])
    if not due:
        require(not int(z["skipped"]) and z["tag"] != "exit_next")
        return
    width = 60 if "minute" in z["mode"] else 900
    t = int(z["end"]) - width
    i = a[:, 0].searchsorted(due)
    require(due <= t and int(z["skipped"]) > 0 and i > 0 and a[i - 1, 0] + width == due)
    close(float(z["observed"]), a[i - 1, 4])
    while i < len(a) and a[i, 0] <= t and a[i, 5] <= 0:
        i += 1
    if z["tag"] == "mark":
        require(i == len(a) or a[i, 0] > t)
        return
    require(z["tag"] == "exit_next" and a[i, 0] == t and a[i, 5] > 0)
    slip = 0.0005 if "stress" in z["mode"] else 0
    close(float(z["exit"]), a[i, 1] * (1 - int(z["side"]) * slip))


def audit(parent, study, roll, safety, guard, out):
    fallback = group(loadcsv(guard / "trades.csv"))
    check_fallback = {key(z): z for z in loadcsv(guard / "feasible.csv")}
    trades = group(loadcsv(study / "trades.csv"))
    safe = group(loadcsv(safety / "trades.csv"))
    log = group(loadcsv(study / "orders.csv"))
    stats = {key(z): z for z in loadcsv(study / "accounts.csv")}
    check_safe = {key(z): z for z in loadcsv(safety / "feasible.csv")}
    require(
        set(safe) == set(fallback) == set(check_fallback) == set(check_safe)
        and len(safe) == 32
    )
    base = [z for z in loadcsv(study / "accounts.csv") if z["policy"] == "original"]
    counts_by_market = {}
    # Identical frozen data and B24 results are required before any comparison.
    previous = loadcsv(parent / "valid/trades.csv")
    align(
        previous,
        [z for z in loadcsv(study / "trades.csv") if z["policy"] == "original"],
    )
    rolling = loadcsv(roll / "rolling.csv")
    align(
        loadcsv(parent / "rolling/rolling.csv"),
        [z for z in rolling if z["policy"] == "original"],
    )
    require(
        len(rolling) == 4712
        and len({(x["start"], x["mode"], x["policy"]) for x in rolling}) == 4712
    )
    require(len(trades) == len(stats) == len(log) == 112)
    counts = Counter()
    for window, ps, data, specs, _, _, modes in universes(parent):
        for mode in modes:
            counts_by_market[window, mode] = len(data)
            for policy in POLICIES:
                k = window, mode, policy
                orders(log[k], len(trades[k]))
                counts["order_events"] += len(log[k])
                for pool, summary, label in [
                    (trades, stats, "standard"),
                    (safe, check_safe, "feasible"),
                    (fallback, check_fallback, "fallback"),
                ]:
                    if k not in pool:
                        continue
                    series = pool[k]
                    require(len(series) == int(summary[k]["fills"]))
                    close(
                        sum(float(z["net"]) for z in series), float(summary[k]["net"])
                    )
                    for z in series:
                        s = z["s"]
                        ledger(z, specs[s], data[s], mode)
                        reprice(z, data[s])
                        if label == "fallback":
                            check_next(z, data[s][0])
                        counts[label] += 1
    for r in base:
        r["names"] = str(counts_by_market[r["window"], r["mode"]])
    align(loadcsv(parent / "valid/summary.csv"), base)
    paired = group(loadcsv(study / "paired.csv"))
    for z in loadcsv(study / "attribution.csv"):
        window, mode, policy = key(z)
        series = paired[key(z)]
        refs = trades[window, mode, "original"]
        require(len(series) == len(refs) == int(z["n"]))
        for t, x in zip(series, refs, strict=True):
            require((t["s"], t["t"], t["start"]) == (x["s"], x["t"], x["start"]))
            require(int(t["end"]) <= int(x["end"]))
            close(float(t["before"]), float(x["net"]))
            close(float(t["gain"]), float(t["net"]) - float(t["before"]))
            counts["paired"] += 1
        for name in ("gain", "before", "net", "saved", "worse", "new_loss", "back"):
            close(sum(float(r[name]) for r in series), float(z[name]))
    output = []
    for mode in ("base", "stress"):
        for policy in POLICIES:
            rows = [z for z in rolling if z["mode"] == mode and z["policy"] == policy]
            pct = np.array([float(r["pct"]) for r in rows])
            worst = rows[pct.argmin()]
            output.append(
                {
                    "mode": mode,
                    "policy": policy,
                    "n": len(rows),
                    "positive": int((pct > 0).sum()),
                    "median": np.median(pct),
                    "minimum": pct.min(),
                    "worst": worst["start"],
                    "last": worst["last"],
                    "maxdd": max(float(x["dd"]) for x in rows),
                    "maxover": max(int(x["over"]) for x in rows),
                }
            )
    out.mkdir()
    export(out / "windows.csv", output)
    export(
        out / "audit.csv",
        [dict(**counts, previous=len(previous), rolling=len(rolling))],
    )
    print(dict(counts), len(previous), len(rolling))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
