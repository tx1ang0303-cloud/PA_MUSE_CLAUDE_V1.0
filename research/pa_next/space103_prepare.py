"""Extend the frozen plans with the prior autumn and third 2024 cohort."""

import sys
from dataclasses import asdict
from pathlib import Path

from cluster89_post import Context
from compare import export, loadcsv
from edge93_signal import choose, delayed, draft
from floor72_run import MAIN
from space103_data import load
from space103_signal import check
from tranche90_run import select
from trend70_data import day
from triangle88_signal import generate
from value75_panel import panel, rank
from verify_minute import require


def fresh(name, raw, specs):
    specs = {s: specs[s] for s in raw}
    lo, mid, hi = map(
        day,
        ("2020-09-01", "2020-11-01", "2021-01-01")
        if name == "prior20"
        else ("2024-01-01", "2024-07-01", "2025-01-01"),
    )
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
                    "pool": name,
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
    windows = loadcsv(folder / "streams/windows.csv")
    signals = loadcsv(folder / "streams/signals.csv")
    require(len(windows) == 141)
    for row, plans in (
        x
        for cohort in ("prior20", "third24")
        for x in fresh(cohort, load(folder / cohort), specs)
    ):
        windows.append(row)
        signals.extend(
            {k: row[k] for k in ("pool", "window", "mode", "arm")} | asdict(p)
            for p in plans
        )
    require(len(windows) == 159)
    export(dest / "windows.csv", windows)
    export(dest / "signals.csv", signals)
    print(len(windows), len(signals))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
