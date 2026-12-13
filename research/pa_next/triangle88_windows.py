"""Cold-start rolling books: never carry positions between windows."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import triangle88_extra as extra
import triangle88_signal as base
from compare import export, loadcsv
from floor72_run import STANDARD
from follow73_run import metrics
from peers86_signal import concentration
from trend70_data import LAST, RECENT, START, date
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_rank import DAY


def trial(task):
    a, b, pool, part, out, later = task
    api = extra if later else base
    api.check()
    rows = []
    d, specs, ranks = panel(a, b, pool)
    rates = {s: dict(f) for s, (_, f) in d.items()}
    plans = api.split(base.generate(d, specs, ranks, START, LAST))
    by = defaultdict(list)
    for arm, ideas in plans.items():
        for p in ideas:
            by[arm, p.drive].append(p)
    for i, lo in enumerate(list(range(START, RECENT + 1, DAY))[part::3]):
        hi = lo + 91 * DAY
        cases = {
            arm: [p for day in range(lo, hi, DAY) for p in by[arm, day]]
            for arm in api.ARMS
        }
        for mode, kw in STANDARD.items():
            for arm, book in api.booked(cases, d, specs, rates, lo, hi, kw):
                rows.append(
                    dict(
                        pool=pool,
                        start=date(lo),
                        last=date(hi - 1),
                        mode=mode,
                        arm=arm,
                        **concentration(book.trades),
                        **metrics(book)[0],
                    )
                )
        if (i + 1) % 50 == 0:
            print(pool, part, i + 1, flush=True)
    export(out, rows)
    return out


def main(a, b, dest, later=False):
    api = extra if later else base
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp, ProcessPoolExecutor(9) as jobs:
        tasks = [
            (a, b, pool, j, Path(tmp) / (pool + str(j) + ".csv"), later)
            for pool in POOLS
            for j in range(3)
        ]
        rows = [r for path in jobs.map(trial, tasks) for r in loadcsv(path)]
    require(len(rows) == 3534 * len(api.ARMS))
    rows.sort(
        key=lambda r: (
            api.ARMS.index(r["arm"]),
            POOLS.index(r["pool"]),
            r["start"],
            r["mode"],
        )
    )
    export(dest / "rolling.csv", rows)
    print(len(rows))


if __name__ == "__main__":
    require(len(sys.argv) == 4 or (len(sys.argv) == 5 and sys.argv[4] == "extra"))
    main(*map(Path, sys.argv[1:4]), later=len(sys.argv) == 5)
