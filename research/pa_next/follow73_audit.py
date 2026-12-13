"""Reprice decisions independently from raw closed candles. Check all event ledgers."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from follow73_data import universes
from follow73_trade import ARMS
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY, FOUR


def test_phase(z, data, mode):
    a, f = data
    width = 60 if "minute" in mode else 900
    start = int(z["start"])
    end = int(z["end"])
    part = int(z["part"])
    d = int(z["side"])
    failure = int(z["failure"])
    time = int(z["decision"])
    arm = z["arm"]

    def period(t):
        b = a[a[:, 0].searchsorted(t - FOUR) : a[:, 0].searchsorted(t)]
        if len(b) != FOUR // width or b[-1, 5] <= 0:
            return None
        b = b[b[:, 5] > 0]
        return (
            d * b[0, 1],
            max(d * b[:, 2 if d == 1 else 3]),
            min(d * b[:, 3 if d == 1 else 2]),
            d * b[-1, 4],
        )

    def mark(t, col=4):
        p = a[a[:, 0].searchsorted(t) - 1, col]
        e = float(z["fill"])
        u = float(z["u"])
        if part and part <= t:
            p = 0.5 * (p + float(z["partial"]))
        paid = 0.0
        for stamp, rate in f[
            f[:, 0].searchsorted(start, side="right") : f[:, 0].searchsorted(t)
        ]:
            j = a[:, 0].searchsorted(stamp) - 1
            while a[j, 5] <= 0:
                j -= 1
            paid += rate * a[j, 4] * (0.5 if part and part <= stamp else 1.0)
        return u * (
            d * (p - e - paid) - (p + e) * (0.0019 if "stress" in mode else 0.0014)
        )

    expect = int(z["eligible"]) and arm in ("extend", "both", "lock", "peak")
    require(bool(int(z["active"])) == bool(expect))
    require(bool(int(z["extended"])) == bool(expect and arm != "lock"))
    require(bool(int(z["scheduled"])) == bool(failure and arm in ("fail", "both")))
    require((end <= start + 5 * FOUR) == (not time))
    if failure:
        require(
            (failure - start) % FOUR == 0
            and start + 2 * FOUR <= failure < end
            and mark(failure) < 0
        )
        require(
            max(period(failure - FOUR)[3], period(failure)[3]) < d * float(z["level"])
        )
        require(int(z["scheduled"]) == (failure if arm in ("fail", "both") else 0))
    if time:
        require(time == start + 5 * FOUR and time < end)
        x, y = period(time - FOUR), period(time)
        require(bool(int(z["valid"])) == bool(x and y))
        is_trend = bool(
            x
            and y
            and y[1] > x[1]
            and y[2] > x[2]
            and y[3] > y[0]
            and 2 * y[3] >= y[1] + y[2]
            and y[3] > d * float(z["entry"])
        )
        require(int(z["trending"]) == is_trend)
        if x and y:
            close(float(z["mark20"]), mark(time))
        if int(z["eligible"]):
            require(is_trend and mark(time) >= 0.5 * float(z["price_risk"]) - 1e-8)
    if int(z["extended"]):
        require(
            int(z["extended"]) == int(z["active"]) == time
            and arm in ("extend", "both", "peak")
        )
    if int(z["active"]):
        require(
            time == int(z["active"])
            and int(z["eligible"]) == 1
            and arm in ("extend", "both", "lock", "peak")
        )
        if arm == "peak":
            # Recompute peak on every real execution bar before the terminal bar.
            bars = a[a[:, 0].searchsorted(start) : a[:, 0].searchsorted(end - width)]
            values = [
                mark(t + width, 2 if d == 1 else 3) for t in bars[bars[:, 5] > 0, 0]
            ]
        else:
            values = [mark(t) for t in range(time, end, FOUR) if period(t)]
        close(max(values), float(z["peak_after"]))
        close(max(values) * 0.5, float(z["gate"]))
        close(max(0.0, float(z["gate"]) - float(z["net"])), float(z["miss"]))
    deadline = start + (3 if int(z["extended"]) else 1) * DAY
    if end > deadline:
        require(
            not (
                a[
                    a[:, 0].searchsorted(deadline - width) : a[:, 0].searchsorted(
                        end - width
                    ),
                    5,
                ]
                > 0
            ).any()
        )


def key(z):
    return z["window"], z["mode"], z["arm"]


def group(rows):
    z = defaultdict(list)
    for r in rows:
        z[key(r)].append(r)
    return z


def main(root, addon, study, rolling, out):
    accounts = loadcsv(study / "accounts.csv")
    fills = loadcsv(study / "trades.csv")
    events = loadcsv(study / "orders.csv")
    windows = loadcsv(rolling / "rolling.csv")
    align(
        loadcsv(root / "valid/summary.csv"), [r for r in accounts if r["arm"] == "base"]
    )
    align(loadcsv(root / "valid/trades.csv"), [r for r in fills if r["arm"] == "base"])
    align(
        loadcsv(root / "rolling/rolling.csv"),
        [r for r in windows if r["arm"] == "base"],
    )
    require(
        len(windows)
        == len({(r["start"], r["mode"], r["arm"]) for r in windows})
        == 589 * 2 * len(ARMS)
    )
    stats = {key(z): z for z in accounts}
    by = group(fills)
    log = group(events)
    require(len(by) == len(stats) == len(log) == 28 * len(ARMS))
    review = Counter()
    for window, ps, data, specs, lo, hi, modes in universes(root, addon):
        for mode in modes:
            for arm in ARMS:
                k = window, mode, arm
                rows = by[k]
                orders(log[k], len(rows))
                require(len(rows) == int(stats[k]["fills"]))
                close(sum(float(z["net"]) for z in rows), float(stats[k]["net"]))
                for z in rows:
                    require(lo <= int(z["t"]) < int(z["end"]) <= hi)
                    s = z["s"]
                    ledger(z, specs[s], data[s], mode)
                    test_phase(z, data[s], mode)
                    for name in ("failure", "decision", "active", "extended"):
                        review[name] += bool(int(z[name]))
    pairs = group(loadcsv(study / "paired.csv"))
    for summary in loadcsv(study / "attribution.csv"):
        w, m, arm = key(summary)
        seq = pairs[w, m, arm]
        for old, r in zip(by[w, m, "base"], seq, strict=True):
            require((old["s"], old["t"], old["start"]) == (r["s"], r["t"], r["start"]))
            close(float(old["net"]), float(r["old_net"]))
            close(float(r["gain"]), float(r["net"]) - float(r["old_net"]))
            review["pairs"] += 1
        for col in ("gain", "worse", "lost", "saved", "back"):
            close(sum(float(x[col]) for x in seq), float(summary[col]))
    table = []
    for mode in ("base", "stress"):
        for arm in ARMS:
            seq = [r for r in windows if r["mode"] == mode and r["arm"] == arm]
            if arm in ("extend", "both", "peak"):
                require(
                    all(
                        int(r["eligible"]) == int(r["extended"]) == int(r["active"])
                        for r in seq
                    )
                )
            changes = np.array([float(z["pct"]) for z in seq])
            low = seq[changes.argmin()]
            table.append(
                {
                    "mode": mode,
                    "arm": arm,
                    "n": len(seq),
                    "positive": int((changes > 0).sum()),
                    "median": np.median(changes),
                    "minimum": changes.min(),
                    "worst": low["start"],
                    "last": low["last"],
                    "maxdd": max(float(r["dd"]) for r in seq),
                    "maxover": max(int(r["over"]) for r in seq),
                    "maxloss": max(int(r["extended_loss"]) for r in seq),
                }
            )
    out.mkdir()
    counts = dict(trades=len(fills), events=len(events), rolling=len(windows), **review)
    export(out / "windows.csv", table)
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
