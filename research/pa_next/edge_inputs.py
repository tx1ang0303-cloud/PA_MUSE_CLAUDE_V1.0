"""Join independently validated blocks to PA24 and retain full counterfactual paths."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from breadth import contexts
from channel import period
from compare import export, loadcsv
from floor_probe import readplan
from legs_inputs import bars
from liquid_study import limit
from regime_study import layout
from second_entry import COLUMNS, scan
from verify_minute import require, same
from window_inputs import calendar


def window(a, p, cap):
    t = p.end
    i, j, k = a[:, 0].searchsorted([t - 900, t, p.expiry])
    if not cap:
        return i, k
    block = a[j:k]
    if (
        (block[:, 5] > 0)
        & (block[:, 2] >= p.entry if p.side == 1 else block[:, 3] <= p.entry)
    ).any():
        deadline = p.exit_by or p.end + 72 * 3600
        k = int(a[:, 0].searchsorted(deadline))
        while k < len(a) and a[k, 5] <= 0:
            k += 1
        require(k < len(a) and a[k, 0] < p.end + 74 * 3600)
        k += 1
    require(
        np.array_equal(a[i:k, 0], np.arange(t - 900, a[k - 1, 0] + 60, 60))
        and a[k - 1, 0] >= p.expiry - 60
    )
    return i, k


def build(specs, items, prior, older, out):
    out.mkdir()
    require(json.loads((prior / "specs.json").read_text()) == specs)
    catalog = loadcsv(prior / "catalog.csv")
    pool = {r["symbol"]: r["reserved"] for r in catalog if r["period"] == "2025"}
    paths = {(str(y), s): folder for y, s, *_, folder in items}
    checks = json.loads((older / "checks.json").read_text())
    eligible = [(r["period"], r["symbol"]) for r in checks if "minutes" in r]
    require(
        len(eligible) == len(set(eligible))
        and {y for y, s in eligible} == {"summer", "winter"}
    )
    ctx = contexts(
        (s, "crypto", bool(int(pool[s])), bars(older / y, s)) for y, s in eligible
    )
    export(
        out / "breadth.csv",
        loadcsv(prior / "breadth.csv") + [z.export() for z in ctx.values()],
    )
    with np.load(prior / "frames.npz") as z:
        frames = dict(z)
    plans = loadcsv(prior / "plans.csv")
    for y, s in eligible:
        folder = older / y
        paths[y, s] = folder
        catalog.append(
            dict(
                period=y, symbol=s, market="crypto", reserved=pool[s], cohort="history"
            )
        )
        b = period(bars(folder, s), False)[COLUMNS].to_numpy(dtype=float)
        frames[y + "_" + s] = b
        a = np.load(folder / (s + ".npy"), mmap_mode="r")
        for r in scan(b, s, "crypto", specs[s], y):
            t = r["end"]
            c = ctx.get((t, "crypto"))
            plans.append(
                dict(
                    r,
                    reserved=pool[s],
                    cohort="history",
                    state=c.state() if c else None,
                    volume_cap=limit(a, t),
                )
            )
    require(len(plans) == len({(int(r["end"]), r["symbol"]) for r in plans}))
    plans.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    groups = defaultdict(list)
    for r in plans:
        groups[r["period"], r["symbol"]].append(r)
    minutes = {}
    for (y, s), rows in sorted(groups.items()):
        folder = paths[y, s]
        a = np.load(folder / (s + ".npy"), mmap_mode="r")
        keep = np.zeros(len(a), bool)
        for r in rows:
            p = readplan(r)
            cap = limit(a, p.end)
            same(cap, r["volume_cap"])
            i, k = window(a, p, cap)
            keep[i:k] = True
        key = y + "_" + s
        minutes[key] = np.array(a[keep])
        with np.load(folder / (s + ".npz")) as z:
            minutes[key + "_rates"] = z["funding"]
    shutil.copyfile(prior / "specs.json", out / "specs.json")
    shutil.copyfile(older / "checks.json", out / "coverage.json")
    export(out / "catalog.csv", catalog)
    export(out / "plans.csv", plans)
    np.savez(out / "frames.npz", **frames)
    np.savez(out / "minutes.npz", **minutes)
    print("signals", len(plans), "histories", len(catalog))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("config", "e", "f", "g", "h", "extra", "prior", "older", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    build(
        *calendar(layout(a.config), a.e, a.f, a.g, a.h, a.extra),
        a.prior,
        a.older,
        a.out,
    )
