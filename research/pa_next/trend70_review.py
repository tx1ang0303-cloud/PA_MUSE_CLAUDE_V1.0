"""Audit ledger arithmetic, cut future candles and examine TP1 resolution in raw minutes."""

import sys
from collections import defaultdict
from decimal import Decimal
from math import isclose
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from prepare import aggregate
from recent_inputs import JOIN
from trend70_data import CUT, LAST, load
from trend70_path import path
from trend70_signals import Signal, orders, snap
from verify_minute import require


def original(row):
    return (
        row["period"] == "full" and row["group"] == "primary" and row["case"] == "base"
    )


def minute_key(t):
    return t["s"] + "_" + t["tp"]


def extract(results, y25, y26, output):
    data = {}
    for t in loadcsv(results / "trades.csv"):
        ts = int(t["tp"])
        if not original(t) or not 0 < ts <= JOIN:
            continue
        arr = np.load((y25 if ts <= CUT else y26) / (t["s"] + ".npy"), mmap_mode="r")
        i = arr[:, 0].searchsorted(ts - 900)
        data[minute_key(t)] = arr[i : i + 15].copy()
    np.savez_compressed(output, **data)


def close(a, b):
    require(isclose(a, b, rel_tol=1e-8, abs_tol=1e-8))


def verify_trade(t, x, f):
    d = int(t["side"])
    u = float(t["u"])
    e = float(t["entry"])
    a = float(t["exit"])
    start = int(t["decision"])
    end = int(t["end"])
    mid = int(t["part_time"])
    require(int(t["t"]) <= start < int(t["t"]) + 3600 and start < end <= LAST)
    require(1 <= int(t["slots"]) <= 5 and (not mid or start < mid <= end))
    q = Decimal(t["lots"]) / 2
    if t["case"].startswith("lots"):
        require(q * 2 == int(t["case"][4:]))
    require(q >= Decimal(str(x["minSz"])) and q % Decimal(str(x["lotSz"])) == 0)
    close(u, float(q) * 2 * float(x["ctVal"]))
    base = float(t["base"])
    for field, cap in [("risk", 0.0025), ("book", 0.0125), ("exposure", 0.90)]:
        require(0 < float(t[field]) <= base * cap + 1e-9)
    if mid:
        a = (a + float(t["partial"])) * 0.5
    gross = d * u * (a - e)
    fee = u * (a + e) * f / 10000
    close(gross, float(t["pnl"]))
    close(fee, float(t["charges"]))
    close(gross - fee - float(t["funding"]), float(t["net"]))
    if float(t["floor"]) > 0:
        require(d * (float(t["floor"]) - float(t["stop"])) >= 0)


def witness(t, x, data, minutes):
    end = int(t["tp"])
    d = int(t["side"])
    s = t["s"]
    e = float(t["entry"])
    tick = float(x["tickSz"])
    b = minutes[minute_key(t)]
    require(np.array_equal(b[:, 0], np.arange(end - 900, end, 60)))
    a = data[0]
    i = a[:, 0].searchsorted(end - 900)
    require(np.allclose(aggregate(b[None, :, :])[0], a[i], rtol=1e-10, atol=1e-10))
    tp = snap(e + 1.5 * (e - float(t["stop"])), tick, d)
    up, dn = (2, 3) if d == 1 else (3, 2)
    first = next(j for j, r in enumerate(b) if r[5] > 0 and d * (r[up] - tp) >= 0)
    adverse = [d * (r[dn] - tp) for r in b[first + 1 :] if r[5] > 0]
    return {
        "s": s,
        "kind": t["kind"],
        "side": d,
        "trim": t["trim"],
        "entry": e,
        "tp": tp,
        "first": int(b[first, 0]),
        "last": end,
        "next_open": a[i + 1, 1] if i + 1 < len(a) else "",
        "retreat": -min(adverse + [0.0]),
        "floor": t["floor"] if int(t["end"]) == end + 900 else "",
        "net": t["net"],
        "tag": t["tag"],
    }


def audit(folder, results, minute_file, out):
    data, specs, ranks = load(folder)
    out.mkdir()
    plans = defaultdict(list)
    for z in loadcsv(results / "signals.csv"):
        p = Signal(
            z["s"],
            z["m"],
            int(z["side"]),
            z["kind"],
            int(z["rank"]),
            int(z["drive"]),
            int(z["t"]),
            float(z["entry"]),
            float(z["stop"]),
            float(z["score"]),
        )
        require(p.t % 3600 == 0 and p.t >= p.drive and p.R >= p.entry * 0.008 - 1e-10)
        plans[p.s].append(p)
    prefixes = 0
    for s, ps in plans.items():
        a = data[s][0]
        for label in ("B", "H1", "H2"):
            subset = [p for p in ps if p.kind == label]
            if not subset:
                continue
            t = subset[len(subset) // 2].t
            regenerated = list(orders(s, specs[s], ranks, a[: a[:, 0].searchsorted(t)]))
            require(
                sorted(regenerated, key=lambda p: p.key) == [p for p in ps if p.t <= t]
            )
            prefixes += 1
    bykey = {p.key: p for group in plans.values() for p in group}
    checks = 0
    paired = []
    examples = []
    totals = defaultdict(float)
    positions = defaultdict(dict)

    def key(t):
        return tuple(t[k] for k in ("kind", "period", "group", "case"))

    with np.load(minute_file) as minutes:
        for t in loadcsv(results / "trades.csv"):
            s = t["s"]
            x = specs[s]
            rate = 19 if "stress" in t["case"] else 7 if t["case"] == "cheap" else 14
            verify_trade(t, x, rate)
            rates = data[s][1]
            a = data[s][0]
            tm = int(t["t"])
            mid = int(t["part_time"])
            at = int(t["decision"])
            end = int(t["end"])
            running = positions[key(t)]
            for other in list(running):
                if running[other] <= tm:
                    del running[other]
            require(s not in running and len(running) < 5)
            running[s] = end
            # Event cash flow independently reconstructed, excluding funding at fill.
            pieces = rates[
                np.searchsorted(rates[:, 0], at, side="right") : np.searchsorted(
                    rates[:, 0], end
                )
            ]
            accrual = sum(
                r
                * a[np.searchsorted(a[:, 0], stamp) - 1, 4]
                * (0.5 if mid and stamp >= mid else 1)
                for stamp, r in pieces
            )
            close(accrual * float(t["u"]) * int(t["side"]), float(t["funding"]))
            checks += 1
            totals[key(t)] += float(t["net"])
            if not original(t):
                continue
            if 0 < int(t["tp"]) <= JOIN:
                examples.append(witness(t, x, data[s], minutes))
            p = bykey[int(t["t"]), s, t["kind"], int(t["side"])]
            locked = path(p, float(x["tickSz"]), data[s], split=False)
            recovery = path(p, float(x["tickSz"]), data[s], recover=True)
            require(locked.decision == recovery.decision == int(t["decision"]))
            u = float(t["u"])
            paired.append(
                {
                    "s": s,
                    "kind": t["kind"],
                    "m": p.m,
                    "t": p.t,
                    "trim": t["trim"] or "none",
                    "tp": t["tp"],
                    "net": t["net"],
                    "fixed": locked.net * u,
                    "recover": recovery.net * u,
                    "diff": float(t["net"]) - locked.net * u,
                }
            )
    for z in loadcsv(results / "summary.csv"):
        close(totals[key(z)], float(z["net"]))
    export(out / "paired.csv", paired)
    export(out / "minute.csv", examples)
    print(
        "prefix",
        prefixes,
        "ledger",
        checks,
        "paired",
        len(paired),
        "minute",
        len(examples),
    )


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    {"extract": extract, "audit": audit}[mode](*map(Path, args))
