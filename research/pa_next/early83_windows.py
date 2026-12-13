"""Daily independent 91-day portfolios on all early rules and both baselines."""

import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export, loadcsv
from early83_defense import EXTRA, replay, validate
from early83_signal import ARMS, check, choose, generate, simulate
from floor72_run import STANDARD
from follow73_run import metrics
from trend70_data import LAST, RECENT, START, date
from value75_more import check as check_panel
from value75_panel import POOLS, panel
from wave71_rank import DAY


def trial(args):
    check_panel()
    check()
    folder, extra, sample, arm = args
    data, specs, ranks = panel(folder, extra, sample)
    if arm in EXTRA:
        validate()
    run = replay if arm in EXTRA else simulate
    plans = choose(
        generate(data, specs, ranks, START, LAST), "burst" if arm in EXTRA else arm
    )
    batches = defaultdict(list)
    for p in plans:
        batches[p.drive].append(p)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    rows = []
    for lo in range(START, RECENT + 1, DAY):
        hi = lo + 91 * DAY
        ps = [p for dt in range(lo, hi, DAY) for p in batches[dt]]
        for mode, kw in STANDARD.items():
            book = run(ps, data, specs, rates, arm, lo, hi, kw)
            early = [r for r in book.trades if r["hours"] < 4]
            rows.append(
                dict(
                    pool=sample,
                    start=date(lo),
                    last=date(hi - 1),
                    mode=mode,
                    arm=arm,
                    early=len(early),
                    early_net=sum(r["net"] for r in early),
                    **metrics(book)[0],
                )
            )
        if len(rows) % 400 == 0:
            print(sample, arm, len(rows), flush=True)
    return rows


def worker(task):
    folder, extra, sample, root, arm = task
    output = root / (sample + arm + ".csv")
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-W",
            "error",
            __file__,
            "worker",
            str(folder),
            str(output),
            str(extra),
            sample,
            arm,
        ],
        check=True,
    )
    return loadcsv(output)


def main(folder, extra, dest, arms=ARMS):
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ThreadPoolExecutor(max_workers=6) as pool,
    ):
        rows = [
            r
            for batch in pool.map(
                worker, [(folder, extra, s, Path(temp), k) for k in arms for s in POOLS]
            )
            for r in batch
        ]
    export(dest / "rolling.csv", rows)
    print(len(rows), "runs", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        export(
            Path(sys.argv[3]),
            trial((Path(sys.argv[2]), Path(sys.argv[4]), sys.argv[5], sys.argv[6])),
        )
    else:
        main(
            *map(Path, sys.argv[1:4]),
            arms={(): ARMS, ("--defense",): ("half", "all")}[tuple(sys.argv[4:])],
        )
