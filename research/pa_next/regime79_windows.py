"""Chronological cold-start validation. Each arm is isolated in its own process."""

import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export, loadcsv
from entry78_reserve import mirror
from entry78_signal import Entry, Position, resolve
from floor72_run import STANDARD
from follow73_run import metrics
from regime79_signal import ARMS, check, prepare
from trend70_data import RECENT, START, date
from value75_more import check as check_panel
from value75_more import keep
from value75_panel import POOLS, panel
from value75_signals import build
from wave71_book import run
from wave71_rank import DAY


def trial(args):
    check_panel()
    check()
    folder, extra, sample, arm = args
    data, specs, ranks = panel(folder, extra, sample)
    plans = [p for p in build(data, specs, ranks) if keep(p, "drive")]
    cases = prepare(plans, data)[0]
    batches = {k: defaultdict(list) for k in cases if arm in (k, "reserve")}
    for k, d in batches.items():
        for p in cases[k]:
            d[p.drive].append(p)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    rows = []
    for lo in range(START, RECENT + 1, DAY):
        hi = lo + 91 * DAY
        ps = {
            k: [p for dt in range(lo, hi, DAY) for p in d[dt]]
            for k, d in batches.items()
        }
        if arm != "reserve":
            active = resolve(ps[arm], data, arm, 0, hi)
        for mode, kw in STANDARD.items():
            if arm == "reserve":
                books = mirror(
                    ps,
                    data,
                    data,
                    specs,
                    rates,
                    kw,
                    lo,
                    hi,
                    policies=dict.fromkeys(ARMS, "guard"),
                )
            else:
                books = {
                    arm: run(
                        active,
                        data,
                        specs,
                        rates,
                        Entry(**kw),
                        lo,
                        hi,
                        trade_type=Position,
                    )
                }
            for k, b in books.items():
                rows.append(
                    dict(
                        pool=sample,
                        route="reserved" if arm == "reserve" else "free",
                        start=date(lo),
                        last=date(hi - 1),
                        mode=mode,
                        arm=k,
                        **metrics(b)[0],
                    )
                )
        if (lo - START) % (200 * DAY) == 0:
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
                worker,
                [
                    (folder, extra, s, Path(temp), k)
                    for k in ("reserve", *arms)
                    for s in POOLS
                ],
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
        main(*map(Path, sys.argv[1:]))
