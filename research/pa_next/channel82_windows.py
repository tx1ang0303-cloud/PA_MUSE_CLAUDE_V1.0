"""Chronological cold-start validation. Each arm is isolated in its own process."""

import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from channel82_clock import Anchored, check_expiry
from channel82_signal import ARMS, check, tag
from channel82_wait import Position, Waiting, confirm
from compare import export, loadcsv
from floor72_run import STANDARD
from follow73_run import metrics
from retain76_trade import Policy, Retain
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
    flags = tag(plans, data)
    clock = arm == "clock"
    if clock:
        check_expiry()
    wait = arm in ("held", "either", "clock")
    if wait:
        confirm()
    tired = frozenset(k for k, c in flags.items() if not c.admit("protect"))
    batches = defaultdict(list)
    for p in plans:
        if wait or flags[p.s, p.t].admit(arm):
            batches[p.drive].append(p)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    rows = []
    for lo in range(START, RECENT + 1, DAY):
        hi = lo + 91 * DAY
        ps = [p for dt in range(lo, hi, DAY) for p in batches[dt]]
        for mode, kw in STANDARD.items():
            rule = (
                Waiting(route="either" if clock else arm, flags=tired, **kw)
                if wait
                else Policy(policy="guard", **kw)
            )
            b = run(
                ps,
                data,
                specs,
                rates,
                rule,
                lo,
                hi,
                trade_type=Anchored if clock else Position if wait else Retain,
            )
            rows.append(
                dict(
                    pool=sample,
                    start=date(lo),
                    last=date(hi - 1),
                    mode=mode,
                    arm=arm,
                    **metrics(b)[0],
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
            arms={
                (): ARMS,
                ("--wait",): ("held",),
                ("--either",): ("either",),
                ("--clock",): ("clock",),
            }[tuple(sys.argv[4:])],
        )
