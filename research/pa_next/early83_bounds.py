"""Hindsight envelope on frozen fills. Deliberately infeasible. Never an order source."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from compare import export
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_audit import close


def bounds(r, bars):
    a, rates = bars
    d = int(r["side"])
    u = float(r["u"])
    start, end = int(r["start"]), int(r["end"])
    j, k = a[:, 0].searchsorted([start, end])
    z = a[j:k]
    require(len(z) > 0 and z[0, 0] == start and z[0, 5] > 0)
    z = z[z[:, 5] > 0]
    e = float(r["fill"])
    # Use the entire bar including impossible pre-entry and post-exit prices;
    # allow closing any fraction at the best price, no fees or adverse carry.
    high = max(e, float(z[:, 2].max()))
    best = high if d > 0 else min(e, float(z[:, 3].min()))
    upside = d * u * (best - e)
    left, right = rates[:, 0].searchsorted([start + 1, end])
    bonus = u * high * sum(max(0.0, -d * rate) for _, rate in rates[left:right])
    cap = upside + bonus
    require(float(r["net"]) <= cap + 1e-7)
    require(float(r["gross"]) <= upside + 1e-7)
    require(-float(r["funding"]) <= bonus + 1e-7)
    return {"best": best, "price": upside, "carry": bonus, "bound": cap}


def read(root, folder):
    with (root / folder / "trades.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if folder == "defense" and r["arm"] == "burst":
                continue
            if r["window"] in ("recent", "full") and r["mode"] in ("base", "stress"):
                yield r


def main(parent, root, dest):
    trades = defaultdict(list)
    for folder in ("accounts", "defense"):
        for r in read(root, folder):
            trades[r["pool"]].append(r)
    cases = []
    groups = defaultdict(list)
    for pool in POOLS:
        data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", pool)
        for r in trades[pool]:
            s = r["s"]
            close(float(r["u"]), float(r["lots"]) * float(specs[s]["ctVal"]))
            k = pool, r["window"], r["mode"], r["arm"]
            x = {
                f: r[f]
                for f in (
                    "pool",
                    "window",
                    "mode",
                    "arm",
                    "s",
                    "start",
                    "end",
                    "side",
                    "fill",
                    "lots",
                    "net",
                    "risk",
                    "nominal",
                )
            }
            for n in (100, 200):
                x[f"risk{n}"] = float(r["risk"]) * n / float(r["lots"])
            x.update(bounds(r, data[s]))
            groups[k].append(x)
            cases.append(x)
        del data
    summary = []
    require(len(groups) == 132)
    for (pool, w, m, arm), z in sorted(groups.items()):
        row = {"pool": pool, "window": w, "mode": m, "arm": arm, "fills": len(z)}
        for f in ("net", "price", "carry", "bound"):
            row[f] = sum(float(x[f]) for x in z)
        for n in (100, 200):
            row[f"within{n}"] = sum(x[f"risk{n}"] <= 1.25 for x in z)
            row[f"actual{n}"] = sum(float(x["lots"]) >= n for x in z)
        row["pct"] = row["bound"] / 5
        summary.append(row)
    dest.mkdir()
    export(dest / "bounds.csv", cases)
    export(dest / "summary.csv", summary)
    print(len(cases), len(summary))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
