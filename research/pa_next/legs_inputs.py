"""Build portable PA23 inputs from the verified public archive caches."""

import argparse
import json
from pathlib import Path

import numpy as np

from archive import HERE
from balance_inputs import metadata
from breadth import contexts
from channel import period
from compare import export
from floor_probe import readplan
from liquid_study import limit
from regime_study import caches, layout, replay
from second_entry import COLUMNS, scan
from verify_minute import require


def load(config, e, f, g, h):
    specs, cohort, folders = metadata(config, e, f, g)
    _, _, items, _ = caches(config)
    markets = {s: m for y, s, m, *_ in items}
    public = {s for y, s, m, held, *_ in items if not held}
    fresh = json.loads((HERE / "cohort_h.json").read_text())
    require(len(fresh) == 52 and not specs.keys() & fresh.keys())
    require(
        {r["symbol"] for r in json.loads((h / "checks.json").read_text())}
        == fresh.keys()
    )
    for s in fresh:
        cohort[s] = "H"
        folders[2026, s] = h
    specs.update(fresh)
    for s, x in specs.items():
        if s not in markets:
            markets[s] = {"1": "crypto", "3": "stock"}[x["instCategory"]]
    return specs, [
        (y, s, markets[s], s not in public, cohort[s], p)
        for (y, s), p in sorted(folders.items())
        if y >= 2025
    ]


def bars(folder, s):
    with np.load(folder / (s + ".npz")) as z:
        return z["bars"]


def rates(f, t):
    i, j = f[:, 0].searchsorted([t - 28800, t + 74 * 3600])
    return f[i:j]


def paths(r, specs, a, f, trace=None):
    p = readplan(r)
    rules = ["reserve"] + (["green"] if int(r["abc"]) else [])
    for rule in rules:
        log = [] if trace else None
        e = replay(
            p,
            r,
            specs,
            {p.symbol} if r["cohort"] == "D" else set(),
            a,
            rates(f, p.end),
            rule=rule,
            trace=log,
        )
        if e:
            require(e["missing"] == 0 and e["trim"] == 0)
            if trace:
                trace(rule, e, p, log)
        yield rule, e


def build(config, e, f, g, h, out):
    out.mkdir()
    specs, universe = load(config, e, f, g, h)
    (out / "specs.json").write_text(json.dumps(specs, sort_keys=True))
    ctx = contexts(
        (s, m, held, bars(folder, s))
        for y, s, m, held, _, folder in universe
        if not held
    )
    export(out / "breadth.csv", [x.export() for x in ctx.values()])
    catalog = [
        dict(period=y, symbol=s, market=m, reserved=int(held), cohort=c)
        for y, s, m, held, c, _ in universe
    ]
    export(out / "catalog.csv", catalog)
    frames = {}
    minutes = {}
    selected = []
    for idx, (y, s, m, held, c, folder) in enumerate(universe):
        if idx % 80 == 0:
            print(idx, len(selected), flush=True)
        key = str(y) + "_" + s
        frames[key] = period(bars(folder, s), m == "stock")[COLUMNS].to_numpy(
            dtype=float
        )
        rows = list(scan(frames[key], s, m, specs[s], y))
        if not rows:
            continue
        a = np.load(folder / (s + ".npy"), mmap_mode="r")
        with np.load(folder / (s + ".npz")) as z:
            fees = z["funding"]
        keep = np.zeros(len(a), dtype=bool)
        for row in rows:
            t = row["end"]
            context = ctx.get((t, m))
            cap = limit(a, t)
            row.update(
                reserved=int(held),
                cohort=c,
                state=context.state() if context else None,
                volume_cap=cap,
            )
            selected.append(row)
            end = row["expiry"] + 60
            if cap:
                for _, event in paths(row, specs, a, fees):
                    if event:
                        end = max(end, event["exit_end"])
            i, j = a[:, 0].searchsorted([t - 900, end])
            if cap and not np.array_equal(a[i:j, 0], np.arange(t - 900, end, 60)):
                raise ValueError("gap " + row["key"])
            keep[i:j] = True
        minutes[key] = np.array(a[keep])
        minutes[key + "_rates"] = fees
    selected.sort(key=lambda r: (r["end"], r["symbol"]))
    require(len(selected) == len({(r["end"], r["symbol"]) for r in selected}))
    export(out / "plans.csv", selected)
    np.savez(out / "frames.npz", **frames)
    np.savez(out / "minutes.npz", **minutes)
    print(len(frames), len(selected), len(minutes) // 2, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("config", "e", "f", "g", "h", "out"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    build(layout(a.config), a.e, a.f, a.g, a.h, a.out)
