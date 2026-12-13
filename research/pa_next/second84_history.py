"""Check all shape hypotheses on the earlier windows and daily cold starts."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare import export, loadcsv
from early83_audit import bootstrap
from early83_run import archives_for
from floor72_run import STANDARD
from follow73_run import metrics
from scale81_audit import group
from second84_cost import ARCS, cases, confirm
from second84_signal import generate, simulate
from trend70_data import LAST, RECENT, START, date
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_audit import close, orders
from wave71_rank import DAY


def work(parent, pool, arm):
    confirm()
    data, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    selected, _ = cases(generate(data, specs, ranks, START, LAST), data)
    plans = selected[arm]
    batches = defaultdict(list)
    for p in plans:
        batches[p.drive].append(p)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    rows = []
    for lo in range(START, RECENT + 1, DAY):
        hi = lo + 91 * DAY
        ps = [p for dt in range(lo, hi, DAY) for p in batches[dt]]
        for mode, kw in STANDARD.items():
            book = simulate(ps, data, specs, rates, arm, lo, hi, kw)
            rows.append(
                dict(
                    pool=pool,
                    start=date(lo),
                    last=date(hi - 1),
                    mode=mode,
                    arm=arm,
                    **metrics(book)[0],
                )
            )
    print(pool, arm, len(rows), flush=True)
    return rows


def old(parent, pool):
    confirm()
    _, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    rows = []
    for w, data, ranks, lo, hi in archives_for(parent, specs, pool):
        selected, _ = cases(generate(data, specs, ranks, lo, hi), data)
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for arm in ("guard", "clock", *ARCS):
            for mode, kw in STANDARD.items():
                book = simulate(selected[arm], data, specs, rates, arm, lo, hi, kw)
                orders(
                    [{k: str(v) for k, v in x.items()} for x in book.log],
                    len(book.trades),
                )
                rows.append(
                    dict(pool=pool, window=w, mode=mode, arm=arm, **metrics(book)[0])
                )
    return rows


def main(parent, root, dest):
    with ProcessPoolExecutor(4) as jobs:
        todo = [
            jobs.submit(work, parent, pool, arm)
            for arm in ("paired", "even", "higher", "reclaim")
            for pool in POOLS
        ]
        past = [jobs.submit(old, parent, pool) for pool in POOLS]
        roll = [r for job in todo for r in job.result()]
        earlier = [r for job in past for r in job.result()]
    require(len(roll) == 14136 and len(earlier) == 336)
    dest.mkdir()
    export(dest / "rolling.csv", roll)
    export(dest / "history.csv", earlier)
    current = loadcsv(root / "cost/accounts.csv")
    oldbooks = loadcsv(root / "accounts/accounts.csv")
    ids = {(r["pool"], r["window"], r["mode"], r["arm"]): r for r in oldbooks + current}
    for r in earlier:
        if r["arm"] in ("guard", "clock"):
            z = ids[r["pool"], r["window"], r["mode"], r["arm"]]
            for f in ("net", "dd", "back", "fills"):
                close(r[f], float(z[f]))
    for r in roll:
        if r["start"] == date(RECENT):
            z = ids[r["pool"], "recent", r["mode"], r["arm"]]
            for f in ("net", "dd", "back", "fills"):
                close(r[f], float(z[f]))
    seq = [
        r
        for r in loadcsv(root / "rolling/rolling.csv")
        if r["arm"] in ("guard", "clock")
    ] + loadcsv(dest / "rolling.csv")
    months = group(loadcsv(root / "cost/months.csv"))
    export(
        dest / "summary.csv",
        list(bootstrap(seq, months, variants=("guard", "clock", *ARCS))),
    )
    print(len(earlier), len(roll))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
