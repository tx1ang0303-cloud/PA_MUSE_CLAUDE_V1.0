"""Audit archived executions from raw OHLCV prefixes, not position callbacks."""

import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from math import ceil, floor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare import export, loadcsv
from early83_run import archives_for
from tranche90_trade import LEVELS, THIRDS, check
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_audit import close
from wave71_rank import FOUR


def prior(a, t, d):
    j = int(a[:, 0].searchsorted(t))
    start = j
    while (
        start and t - int(a[start - 1, 0]) == (j - start + 1) * 900 and j - start < 2880
    ):
        start -= 1
    bars = []
    while j - 16 >= start:
        rows = a[j - 16 : j]
        live = rows[rows[:, 5] > 0]
        v = max(d * live[:, 2 if d > 0 else 3], default=-np.inf)
        bars.append((int(rows[0, 0]), v, rows[-1, 5] > 0))
        j -= 16
    return [
        (stamp, d * v)
        for i, (stamp, v, _) in enumerate(bars)
        if 0 < i < len(bars) - 1
        and all(z[2] for z in bars[i - 1 : i + 2])
        and v > bars[i + 1][1]
        and all(z[1] < v for z in bars[:i])
    ]


def inspect(z, spec, raw, data, cache):
    a, f = data
    e, x, u = map(float, [z["fill"], z["exit"], z["u"]])
    t, start, part, quarter, end, d = map(
        int, [z[k] for k in ("t", "start", "part", "quarter", "end", "side")]
    )
    step = 60 if "minute" in z["mode"] else 900
    stress = "stress" in z["mode"]
    fee = 0.0019 if stress else 0.0014
    slip = 1 - d * (0.0005 if stress else 0)
    tick = float(spec["tickSz"])
    risk = d * (e - float(z["stop"]))
    lots = Decimal(z["lots"])
    close(float(lots) * float(spec["ctVal"]), u)
    require(
        lots / 2 >= Decimal(spec["minSz"]) and lots / 2 % Decimal(spec["lotSz"]) == 0
    )
    require(t <= start < end and (not part or start < part <= end))
    require(d * (float(z["floor"]) - float(z["stop"])) >= -1e-10)
    price = float(z["partial"])
    target = float(z["limit"])
    kind = z["arm"].split("_")[0]
    toward = lambda v: (ceil(v - 1e-7) if d > 0 else floor(v + 1e-7)) * tick
    away = lambda v: (floor(v + 1e-7) if d > 0 else ceil(v - 1e-7)) * tick

    def bar(ts):
        i = int(a[:, 0].searchsorted(ts - step))
        require(a[i, 0] == ts - step and a[i, 5] > 0)
        return a[i]

    if kind in LEVELS:
        key = z["s"], t, d
        if key not in cache:
            cache[key] = prior(raw, t, d)
        found = False
        minimum = 0.5 if kind == "near" else 1
        for stamp, v in cache[key]:
            candidate = round(away(v / tick - d), 12)
            if (
                candidate <= 0
                or d * (candidate - e) < risk * minimum - tick * 1e-9
                or d * (candidate - round(toward((e + 2 * d * risk) / tick), 12))
                >= -tick * 1e-7
            ):
                continue
            close(candidate, target)
            require(int(z["pivot"]) == stamp and stamp <= t - 2 * FOUR)
            found = True
            break
        if not found:
            require(not target and not int(z["pivot"]))
    if kind == "one":
        close(target, toward((e + d * risk) / tick))
    if z["trim"] in ("one", "pivot"):
        close(target, price)
        require(
            part > start + step
            and d * (bar(part)[2 if d > 0 else 3] - price) >= tick * 0.99999
        )
    total = x
    if part:
        total = (x + price) / 2
    if quarter:
        target3 = float(z["third"])
        require(
            kind in THIRDS
            and 0 < part <= quarter <= end
            and quarter > start + step
            and 0 < int(z["tp"]) <= quarter
        )
        require(
            lots / 4 >= Decimal(spec["minSz"])
            and lots / 4 % Decimal(spec["lotSz"]) == 0
        )
        close(target3, toward((e + 3 * d * risk) / tick))
        require(d * (bar(quarter)[2 if d > 0 else 3] - target3) >= tick * 0.99999)
        total += (target3 - x) / 4
    left, right = f[:, 0].searchsorted([start + 1, end])
    payments = []
    for stamp, rate in f[left:right]:
        j = int(a[:, 0].searchsorted(stamp)) - 1
        while j >= 0 and a[j, 5] <= 0:
            j -= 1
        require(j >= 0 and a[j, 0] >= start)
        payments.append((int(stamp), d * u * rate * a[j, 4]))

    def paid(ts):
        return sum(v for time, v in payments if time < ts)

    full = paid(end)
    cost = (e + total) * u * fee
    gross = d * (total - e) * u
    funding = full
    if part:
        funding -= 0.5 * (full - paid(part))
        close(
            float(z["half_net"]),
            0.5 * (d * (price - e) * u - (e + price) * fee * u - paid(part)),
        )
    if quarter:
        funding -= 0.25 * (full - paid(quarter))
    for k, v in [
        ("funding", funding),
        ("gross", gross),
        ("fees", cost),
        ("net", gross - cost - funding),
    ]:
        close(float(z[k]), v)
    if "gain" in z:
        close(float(z["gain"]), float(z["net"]) - float(z["ref_net"]))
    updates = json.loads(z.get("updates", "[]"))
    prev = 0
    for ts, old, new, need, net, last, due in updates:
        require(part and part <= ts < end and not quarter and z["profit"] == "1")
        require(d * (new - old) > 0 and (not prev or d * (old - prev) >= -tick * 1e-7))
        close(bar(ts)[4], last)

        def liquidation(fill, ts=ts):
            px = (price + fill * slip) / 2
            return u * (d * (px - e) - fee * (px + e)) - 0.5 * (paid(part) + paid(ts))

        close(net, liquidation(old))
        close(
            need,
            (float(z["half_net"]) if z["arm"].endswith("_bank") else 0)
            + e * u * 0.00005,
        )
        require(
            net < need
            and liquidation(new) >= need - 1e-8
            and liquidation(new - d * tick) < need + 1e-8
        )
        require(bool(due) == (new <= 0 or d * (last - new) < tick * (1 - 1e-7)))
        if not due:
            prev = new
    stops = json.loads(z["stops"])
    old = 0
    for ts, stop, behind, profit in stops:
        require(
            ts % 900 == 0
            and ts - 900 > start
            and ts <= (part or end) - step
            and profit > 1e-8
        )
        chunk = a[a[:, 0].searchsorted(ts - 900) : a[:, 0].searchsorted(ts)]
        require(len(chunk) * step == 900 and chunk[-1, 5] > 0)
        lo = min(d * chunk[chunk[:, 5] > 0, 3 if d > 0 else 2])
        close(away(d * lo / tick - d), stop)
        require(d * (stop - behind) > 0 and (not old or d * (stop - old) > 0))
        close(profit, u * (d * (stop * slip - e) - fee * (e + stop * slip)) - paid(ts))
        old = stop
    if z["trim"] == "brake":
        b = bar(part)
        require(old and d * (b[3 if d > 0 else 2] - old) <= 0)
        close(price, d * min(d * b[1], d * old) * slip)
    return len(stops) + len(updates)


def worker(args):
    parent, snapshot, folder, pool = args
    records = defaultdict(list)
    with (folder / "trades.csv").open(encoding="utf-8-sig") as f:
        for z in csv.DictReader(f):
            if z["pool"] == pool:
                records[z["window"], "minute" in z["mode"]].append(z)
    report = []

    def audit(w, raw, data, specs, minute=False):
        cache = {}
        rows = records.pop((w, minute), [])
        count = 0
        for z in rows:
            try:
                count += inspect(z, specs[z["s"]], raw[z["s"]][0], data[z["s"]], cache)
            except Exception as e:
                raise ValueError(z) from e
        report.append(
            {
                "pool": pool,
                "window": w,
                "minute": int(minute),
                "fills": len(rows),
                "pivots": len(cache),
                "updates": count,
                "halves": sum(int(z["part"]) > 0 for z in rows),
                "quarters": sum(int(z["quarter"]) > 0 for z in rows),
            }
        )

    if pool == "paired":
        for w, raw, data, specs, *_ in pairs(parent):
            audit(w, raw, data, specs)
    else:
        raw, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", pool)
        for w in ("full", "early", "later", "recent", "common"):
            audit(w, raw, raw, specs)
        names = {z["s"] for z in records["common", True]}
        minutes = load(
            parent, snapshot, raw, [SimpleNamespace(s=s, t=0) for s in sorted(names)]
        )
        audit("common", raw, minutes, specs, True)
        for w, extra, *_ in archives_for(parent, specs, pool):
            audit(w, extra, extra, specs)
    require(not records)
    return report


def main(parent, snapshot, folder, dest):
    check()
    dest.mkdir()
    with ProcessPoolExecutor(4) as pool:
        rows = [
            r
            for g in pool.map(
                worker, [(parent, snapshot, folder, p) for p in (*POOLS, "paired")]
            )
            for r in g
        ]
    n = sum(int(r["fills"]) for r in loadcsv(folder / "accounts.csv"))
    require(n == sum(r["fills"] for r in rows))
    export(dest / "review.csv", rows)
    print(
        {
            k: sum(r[k] for r in rows)
            for k in ("fills", "pivots", "updates", "halves", "quarters")
        }
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
