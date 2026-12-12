"""Append three disjoint PA tests. Old rows, frames, rates and prices are not rewritten."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from archive import utc
from breadth import contexts
from channel import period
from compare import export, loadcsv
from edge_inputs import window
from legs_inputs import bars
from liquid_study import limit
from payoff_study import ranking
from second_entry import COLUMNS, scan
from verify_minute import require


def additional(prior, cache, recent):
    cat = loadcsv(prior / "catalog.csv")
    reserved = {e["symbol"]: e["reserved"] for e in cat if e["period"] == "2025"}
    earlier = json.loads((cache / "checks.json").read_text())
    items = []
    for row in earlier:
        if "minutes" in row:
            y, s = row["period"], row["symbol"]
            require(y in ("spring", "july") and not row["proxy"])
            items.append(
                (
                    dict(
                        period=y,
                        symbol=s,
                        market="crypto",
                        reserved=reserved[s],
                        cohort=y,
                    ),
                    cache / y,
                )
            )
    checks = json.loads((recent / "checks.json").read_text())
    universe = {r["symbol"]: r["market"] for r in cat if r["period"] == "2026"}
    require({r["symbol"]: r["market"] for r in checks} == universe)
    for row in cat:
        if row["period"] == "2026":
            items.append((dict(row, period="recent"), recent))
    require(len(items) == len({(r["period"], r["symbol"]) for r, folder in items}))
    return items


def build(prior, cache, recent, out):
    out.mkdir()
    specs = json.loads((prior / "specs.json").read_text())
    rows = loadcsv(prior / "plans.csv")
    items = additional(prior, cache, recent)
    with np.load(prior / "frames.npz") as f:
        frames = dict(f)
    with np.load(prior / "minutes.npz") as f:
        minutes = dict(f)
    old = loadcsv(prior / "breadth.csv")
    prior_signals = {(int(r["end"]), r["market"]) for r in rows}
    stamps = {(int(r["stamp"]), r["market"]): r for r in old}
    original = len(stamps)
    require(original == len(old))
    for y, start, cut in [
        ("spring", "2024-02-01", "2024-06-01"),
        ("july", "2024-07-01", "2024-09-01"),
        ("recent", "2026-11-27", "2026-12-12"),
    ]:
        current = [(r, p) for r, p in items if r["period"] == y]
        ctx = contexts(
            (
                (
                    r["symbol"],
                    r["market"],
                    bool(int(r["reserved"])),
                    bars(p, r["symbol"]),
                )
                for r, p in current
                if r["reserved"] == "0"
            ),
            start=utc(start) // 1000,
            stop=utc(cut) // 1000,
        )
        for key, c in ctx.items():
            if key in stamps:
                require(y in ("july", "recent") and key not in prior_signals)
            stamps[key] = c.export()
        for r, p in current:
            s, m = r["symbol"], r["market"]
            name = y + "_" + s
            require(name not in frames)
            b = period(bars(p, s), m == "stock")[COLUMNS].to_numpy(dtype=float)
            frames[name] = b
            a = np.load(p / (s + ".npy"), mmap_mode="r")
            keep = np.zeros(len(a), bool)
            for plan in scan(b, s, m, specs[s], y):
                t = plan["end"]
                cap = limit(a, t)
                c = ctx.get((t, m))
                plan.update(
                    reserved=r["reserved"],
                    cohort=r["cohort"],
                    state=c.state() if c else None,
                    volume_cap=cap,
                )
                i, k = window(a, ranking(plan, "floor"), cap)
                keep[i:k] = True
                rows.append(plan)
            if keep.any():
                minutes[name] = np.array(a[keep])
                with np.load(p / (s + ".npz")) as z:
                    minutes[name + "_rates"] = z["funding"]
    rows.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    require(
        len(rows)
        == len({(r["end"], r["symbol"]) for r in rows})
        == len({r["key"] for r in rows})
    )
    export(out / "plans.csv", rows)
    export(out / "catalog.csv", loadcsv(prior / "catalog.csv") + [r for r, p in items])
    export(out / "breadth.csv", [stamps[k] for k in sorted(stamps)])
    for filename in ("specs.json", "coverage.json"):
        shutil.copyfile(prior / filename, out / filename)
    shutil.copyfile(cache / "checks.json", out / "earlier.json")
    shutil.copyfile(recent / "checks.json", out / "recent.json")
    np.savez(out / "frames.npz", **frames)
    np.savez(out / "minutes.npz", **minutes)
    print("signals", len(rows), "histories", len(frames), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("prior", "cache", "recent", "out"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    build(a.prior, a.cache, a.recent, a.out)
