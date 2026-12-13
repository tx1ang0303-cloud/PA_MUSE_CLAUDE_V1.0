"""Cold-start rolling books: each has an independently restarted shadow."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import swing87_earlier as exploratory
import swing87_engine as main_trial
from compare import export, loadcsv
from floor72_run import STANDARD
from follow73_run import metrics
from peers86_signal import concentration, generate
from trend70_data import LAST, RECENT, START, date
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_rank import DAY


def trial(task):
    a, b, pool, part, out, extra = task
    api = exploratory if extra else main_trial
    api.check()
    rows = []
    d, specs, ranks = panel(a, b, pool)
    rates = {s: dict(f) for s, (_, f) in d.items()}
    plans = api.split(generate(d, specs, ranks, START, LAST))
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


def main(a, b, dest, extra=False):
    api = exploratory if extra else main_trial
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp, ProcessPoolExecutor(9) as jobs:
        tasks = [
            (a, b, pool, j, Path(tmp) / (pool + str(j) + ".csv"), extra)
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
    main(*map(Path, sys.argv[1:4]), extra=len(sys.argv) == 5)
