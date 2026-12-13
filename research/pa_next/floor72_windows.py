"""Chronological cold-start validation. Each policy is isolated in its own process."""

import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export, loadcsv
from floor72_run import STANDARD, metrics, subset
from floor72_trade import POLICIES, Protected, Protection, check
from trend70_data import RECENT, START, date, load
from wave71_book import run
from wave71_rank import DAY


def trial(args):
    folder, policy = args
    check()
    data, specs, ranks = load(folder / "inputs")
    batches = defaultdict(list)
    for p in subset(data, specs, ranks):
        batches[p.drive].append(p)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    rows = []
    for lo in range(START, RECENT + 1, DAY):
        hi = lo + 91 * DAY
        ps = [p for dt in range(lo, hi, DAY) for p in batches[dt]]
        for mode, kw in STANDARD.items():
            rule = Protection(policy=policy, **kw)
            b = run(ps, data, specs, rates, rule, lo, hi, trade_type=Protected)
            rows.append(
                dict(
                    start=date(lo),
                    last=date(hi - 1),
                    mode=mode,
                    policy=policy,
                    **metrics(b)[0],
                )
            )
        if len(rows) % 400 == 0:
            print(policy, len(rows), flush=True)
    return rows


def worker(task):
    folder, root, policy = task
    output = root / (policy + ".csv")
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
            policy,
        ],
        check=True,
    )
    return loadcsv(output)


def main(folder, dest):
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        rows = [
            r
            for batch in pool.map(worker, [(folder, Path(temp), k) for k in POLICIES])
            for r in batch
        ]
    export(dest / "rolling.csv", rows)
    print(len(rows), "runs", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        export(Path(sys.argv[3]), trial((Path(sys.argv[2]), sys.argv[4])))
    else:
        main(*map(Path, sys.argv[1:]))
