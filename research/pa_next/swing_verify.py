"""Verify archives at the data boundary and causality against truncated inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from archive import HERE, utc
from compare import loadcsv
from prepare import universe
from swing_setup import plan_pair
from swing_study import history
from verify_minute import audit, require, same


def verify(base, y25, added, folder):
    output = {}
    extra = json.loads((HERE / "confirmation.json").read_text())
    specs = json.loads((HERE / "products.json").read_text()) | extra
    symbols = universe() | {s: ("unseen", "stock") for s in extra}
    report = json.loads((folder / "report.json").read_text())
    results = report["results"]
    require(len(results) == 18)
    total = 0
    for label, info in results.items():
        output[label] = audit(folder, label, info, specs)
        require(output[label] == report["checks"][label])
    sample = defaultdict(list)
    caps = defaultdict(list)
    entries = defaultdict(list)
    for label in results:
        year = 2025 if label.startswith("earlier_") else 2026
        kind = label.split("_")[1]
        if "_protected_" in label:
            for r in loadcsv(folder / (label + "_decisions.csv")):
                caps[year, r["symbol"]].append(r)
        for r in loadcsv(folder / (label + ".csv")):
            entries[year, r["symbol"]].append((r, kind, label))
    count = 0
    for year in (2025, 2026):
        for kind in ("limit", "stop"):
            for r in loadcsv(folder / f"signals_{year}_{kind}.csv"):
                sample[year, r["symbol"]].append((r, kind))
        for s, (cohort, market) in symbols.items():
            if year == 2025 and market == "stock":
                continue
            source = y25 if year == 2025 else added if cohort == "unseen" else base
            minutes, raw, _ = history(source, s)
            plans = {(r["key"], kind): r for r, kind in sample[year, s]}
            for month in (6, 9, 11):
                cut = utc(f"{year}-{month:02d}-01") // 1000
                earlier = plan_pair(s, market, specs[s], year, raw[raw[:, 0] < cut])
                require(
                    len(earlier) == sum(int(r["end"]) <= cut for r in plans.values())
                )
                for g in earlier:
                    r = plans[g.plan.key, g.kind]
                    for k in (
                        "entry",
                        "stop",
                        "target",
                        "decision_time",
                        "known_at",
                        "wave_start",
                        "extreme_end",
                    ):
                        same(getattr(g.plan, k), r[k])
                    same(g.first, r["first"])
                    same(g.pivot_level, r["pivot"])
                    require(int(g.sweep) == int(r["sweep"]))
                count += 1
            for r in caps[year, s]:
                stamp = int(r["signal"])
                i = int(minutes[:, 0].searchsorted(stamp))
                vols = minutes[i - 15 : i, 5].tolist()
                require(
                    len(vols) == 15 and vols[-1] > 0 and sum(v > 0 for v in vols) >= 12
                )
                require(float(r["margin"]) <= median(vols) * 0.10 + 1e-9)
                total += 1
            for r, kind, label in entries[year, s]:
                p = plans[r["key"], kind]
                t = int(r["entry_time"])
                i = int(minutes[:, 0].searchsorted(t))
                a = minutes[i]
                require(t == a[0] and a[5] > 0)
                side = int(r["side"])
                price = float(r["entry"])
                actual = float(r["qty"]) * float(specs[s]["ctVal"]) * price
                same(actual / a[5], r["participation"])
                requested = float(p["entry"])
                if kind == "limit":
                    same(price, requested)
                    adverse = a[3] if side == 1 else a[2]
                    require(
                        side * (price - adverse)
                        >= float(specs[s]["tickSz"]) * (1 - 1e-8)
                    )
                else:
                    require((a[2] if side == 1 else -a[3]) >= side * requested)
                    if "_protected_" in label:
                        require(
                            side * (price - requested) <= 0.0005 * requested + 1e-10
                            and side * (a[1] - price) <= 0
                        )
    return dict(
        prefix_checks=count,
        capped_reservations=total,
        ledger=output,
        paired_symbol_years=len(symbols) + 56,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("base", "y25", "added", "folder"):
        a.add_argument(k, type=Path)
    p = a.parse_args()
    print(json.dumps(verify(p.base, p.y25, p.added, p.folder), indent=1))
