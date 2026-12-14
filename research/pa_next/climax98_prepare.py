"""Extend the original PA97 bank plan set with an untouched calendar panel."""

import sys
from dataclasses import asdict
from pathlib import Path

from climax98_data import load
from climax98_signal import check
from cluster89_post import Context
from compare import export, loadcsv
from edge93_signal import choose, delayed, draft
from floor72_run import MAIN
from quality97_data import load as old
from quality97_prepare import extend
from tranche90_run import select
from trend70_data import day
from triangle88_signal import generate
from value75_panel import panel, rank
from verify_minute import require


def fresh(raw, specs):
    specs = {s: specs[s] for s in raw}
    lo, mid, hi = map(day, ("2024-01-01", "2024-07-01", "2025-01-01"))
    ideas = generate(raw, specs, rank(raw, specs), lo, hi)
    ctx = Context()
    for w, x, y in (("year", lo, hi), ("first", lo, mid), ("second", mid, hi)):
        old = select(ctx, w, [p for p in ideas if x <= p.t < y], x, y)["tandem"]
        seq = choose([draft(p, raw[p.s][0]) for p in old], raw, specs, y, "bank")
        for m in MAIN:
            plans = (
                [v for p in seq if (v := delayed(p, raw[p.s][0], y))]
                if m == "delay"
                else seq
            )
            yield (
                {
                    "pool": "side24",
                    "window": w,
                    "mode": m,
                    "arm": "bank",
                    "lo": x,
                    "hi": y,
                    "n": len(plans),
                },
                plans,
            )


def main(parent, folder, dest):
    check()
    dest.mkdir()
    _, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    windows = [r for r in loadcsv(folder / "seed/windows.csv") if r["arm"] == "bank"]
    signals = [r for r in loadcsv(folder / "seed/signals.csv") if r["arm"] == "bank"]
    for loader, fn, name in ((old, extend, "side23"), (load, fresh, "side24")):
        for row, plans in fn(loader(folder / name), specs):
            windows.append(row)
            signals.extend(
                {k: row[k] for k in ("pool", "window", "mode", "arm")} | asdict(p)
                for p in plans
            )
    require(len(windows) == 123)
    export(dest / "windows.csv", windows)
    export(dest / "signals.csv", signals)
    print(len(windows), len(signals))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
