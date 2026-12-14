"""Cold-start rolling books: never carry positions between windows."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cluster89_post as post
import triangle88_signal as base
from compare import export, loadcsv
from floor72_run import STANDARD
from tranche90_run import select, totals
from tranche90_trade import ARMS, SIGNALS, Levels, check, simulate
from trend70_data import LAST, RECENT, START, date
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_rank import DAY

TASKS = [
    (s, k) for s in SIGNALS for k in ARMS if s == "divide" or k in ("base", "staged")
]


def trial(task, tasks=TASKS):
    a, b, pool, part, out = task
    check()
    rows = []
    d, specs, ranks = panel(a, b, pool)
    rates = {s: dict(f) for s, (_, f) in d.items()}
    levels = Levels(d)
    plans = select(
        post.Context(), "full", base.generate(d, specs, ranks, START, LAST), START, LAST
    )
    by = defaultdict(list)
    for signal, ideas in plans.items():
        for p in ideas:
            by[signal, p.drive].append(p)
    for i, lo in enumerate(list(range(START, RECENT + 1, DAY))[part::3]):
        hi = lo + 91 * DAY
        cases = {
            s: [p for day in range(lo, hi, DAY) for p in by[s, day]] for s in SIGNALS
        }
        for mode, kw in STANDARD.items():
            for signal, arm in tasks:
                b = simulate(cases[signal], d, specs, rates, lo, hi, kw, arm, levels)
                rows.append(
                    dict(
                        pool=pool,
                        start=date(lo),
                        last=date(hi - 1),
                        mode=mode,
                        signal=signal,
                        arm=arm,
                        **totals(b)[0],
                    )
                )
        if (i + 1) % 50 == 0:
            print(pool, part, i + 1, flush=True)
    export(out, rows)
    return out


def main(a, b, dest, taskspec=TASKS):
    from functools import partial

    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as tmp,
        ProcessPoolExecutor(6 if len(taskspec) < 4 else 9) as jobs,
    ):
        tasks = [
            (a, b, pool, j, Path(tmp) / (pool + str(j) + ".csv"))
            for pool in POOLS
            for j in range(3)
        ]
        rows = [
            r
            for path in jobs.map(partial(trial, tasks=taskspec), tasks)
            for r in loadcsv(path)
        ]
    require(len(rows) == 3534 * len(taskspec))
    rows.sort(
        key=lambda r: (
            taskspec.index((r["signal"], r["arm"])),
            POOLS.index(r["pool"]),
            r["start"],
            r["mode"],
        )
    )
    export(dest / "rolling.csv", rows)
    print(len(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
