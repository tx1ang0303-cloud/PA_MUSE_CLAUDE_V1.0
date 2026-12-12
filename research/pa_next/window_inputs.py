"""Build PA24 history windows. All PA23 entry observations must match by identity."""

import argparse
import json
from pathlib import Path

import numpy as np

from archive import HERE
from breadth import contexts
from channel import period
from compare import export
from floor_probe import readplan
from legs_inputs import bars, load
from liquid_study import limit
from regime_study import layout
from second_entry import COLUMNS, scan
from verify_minute import require
from window_order import duration, outcomes


def calendar(conf, e, f, g, h, extra):
    specs, items = load(conf, e, f, g, h)
    extra_set = json.loads((HERE / "window_symbols.json").read_text())
    require(set(specs).isdisjoint(extra_set["I"]))
    specs.update(extra_set["I"])
    for section in ("back", "I"):
        checks = json.loads((extra / (section + "_checks.json")).read_text())
        require({r["symbol"] for r in checks} == set(extra_set[section]))
        require(
            all(
                r["max_fee_gap"] <= 28800 and 0 <= r["fee_end"] <= 28800 for r in checks
            )
        )
    for s in extra_set["old"]:
        items.append((2024, s, "crypto", False, "old", conf.fit))
    for s in extra_set["back"]:
        items.append((2024, s, "crypto", True, "back", extra))
    for s, r in extra_set["I"].items():
        items.append(
            (
                2026,
                s,
                {"1": "crypto", "3": "stock"}[r["instCategory"]],
                True,
                "I",
                extra,
            )
        )
    require(
        len(specs) == 512 and len({(y, s) for y, s, *_ in items}) == len(items) == 805
    )
    return specs, sorted(items)


def build(specs, items, previous, out):
    out.mkdir()
    ctx = contexts(
        (s, m, held, bars(folder, s)) for y, s, m, held, _, folder in items if not held
    )
    export(out / "breadth.csv", [x.export() for x in ctx.values()])
    (out / "specs.json").write_text(json.dumps(specs, sort_keys=True))
    export(
        out / "catalog.csv",
        [
            dict(period=y, symbol=s, market=m, reserved=int(held), cohort=c)
            for y, s, m, held, c, _ in items
        ],
    )
    frames = {}
    minutes = {}
    observations = []
    legacy = []
    for idx, (y, s, m, held, c, folder) in enumerate(items):
        key = str(y) + "_" + s
        b = period(bars(folder, s), m == "stock")[COLUMNS].to_numpy(dtype=float)
        frames[key] = b
        rows = list(scan(b, s, m, specs[s], y))
        if idx % 80 == 0:
            print(idx, len(observations), flush=True)
        if not rows:
            continue
        a = np.load(folder / (s + ".npy"), mmap_mode="r")
        with np.load(folder / (s + ".npz")) as z:
            fees = z["funding"]
        keep = np.zeros(len(a), bool)
        for r in rows:
            p = readplan(r)
            t = p.end
            state = ctx.get((t, m))
            cap = limit(a, t)
            r.update(
                reserved=int(held),
                cohort=c,
                state=state.state() if state else None,
                volume_cap=cap,
            )
            observations.append(r)
            if y > 2024 and c != "I":
                legacy.append(r)
            end = t + duration(p) + 60
            if cap:
                touch, events = outcomes(r, specs, a, fees)
                end = max([end] + [e["exit_end"] for e in events.values()])
            i, j = a[:, 0].searchsorted([t - 900, end])
            if cap and not np.array_equal(a[i:j, 0], np.arange(t - 900, end, 60)):
                raise ValueError("coverage " + p.key)
            keep[i:j] = True
        minutes[key] = np.array(a[keep])
        minutes[key + "_rates"] = fees
    for name, rows in [("plans", observations), ("parent", legacy)]:
        rows.sort(key=lambda r: (r["end"], r["symbol"]))
        require(len(rows) == len({(r["end"], r["symbol"]) for r in rows}))
        export(out / (name + ".csv"), rows)
    require((out / "parent.csv").read_bytes() == (previous / "plans.csv").read_bytes())
    np.savez(out / "frames.npz", **frames)
    np.savez(out / "minutes.npz", **minutes)
    print("finished", len(observations), len(frames), len(minutes) // 2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("config", "e", "f", "g", "h", "extra", "previous", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    build(*calendar(layout(a.config), a.e, a.f, a.g, a.h, a.extra), a.previous, a.out)
