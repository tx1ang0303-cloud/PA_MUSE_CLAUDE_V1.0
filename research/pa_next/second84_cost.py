"""Price geometry and account cost sensitivity, after the main protocol."""

import hashlib
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from channel82_run import record
from compare import export, loadcsv
from early83_run import compare
from floor72_run import MINUTE, STANDARD
from prepare import aggregate
from second84_minute import load
from second84_signal import ARMS, check, choose, generate, simulate
from trend70_data import JOIN, LAST, RECENT, START
from value75_panel import POOLS, panel
from verify_minute import require

ARCS = ("even", "higher", "reclaim", "paired")
COST = {"free": {"fee": 0}, "five": {"fee": 5}, "ten": {"fee": 10}}


def confirm():
    check()
    raw = Path(__file__).with_name("second84_addendum.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(raw.encode()).hexdigest()
        == "80bcc3ed98f859ecef16bd8b9738db8ea3a4788f3508d971a7bce00bf9b3b9a9"
    )


def geometry(p, tape):
    d = p.side
    i, j = tape[:, 0].searchsorted([p.pole_time, p.t])
    z = aggregate(tape[i:j].reshape(-1, 4, 6))
    h = d * z[:, 2 if d > 0 else 3]
    low = d * z[:, 3 if d > 0 else 2]
    mid = int(z[:, 0].searchsorted(p.recovery))
    require(0 < mid < len(z) - 1 and z[mid, 0] == p.recovery)
    tail = mid + 1 + int(np.flatnonzero(np.diff(low[mid:]) < 0)[0])
    x = min(low[:mid])
    y = min(low[tail:])
    a = h[0] - x
    b = max(h[mid:]) - y
    require(a > 0 and b > 0)
    ratio = b / a
    even = bool(0.5 <= ratio <= 2)
    return {
        "first": d * x,
        "second": d * y,
        "length_a": a,
        "length_b": b,
        "ratio": ratio,
        "even": even,
        "higher": bool(even and y > x),
        "reclaim": bool(even and y < x < d * z[-1, 4]),
    }


def cases(all_plans, raw):
    choices = {k: choose(all_plans, k) for k in ARMS}
    diag = {(p.s, p.t): geometry(p, raw[p.s][0]) for p in choices["second"]}
    for arm in ARCS[:-1]:
        choices[arm] = [p for p in choices["second"] if diag[p.s, p.t][arm]]
    pairs = {}
    for p in sorted(
        choices["clock"] + choices["reclaim"],
        key=lambda p: (p.t, p.attempt, -p.score, p.s),
    ):
        pairs.setdefault((p.s, p.drive), p)
    choices["paired"] = list(pairs.values())
    return choices, diag


def job(parent, minutes, dest, pool):
    confirm()
    raw, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    all_plans = generate(raw, specs, ranks, START, LAST)
    choices, diag = cases(all_plans, raw)
    tabs = defaultdict(list)
    for p in choices["second"]:
        tabs["geometry"].append(dict(pool=pool, **asdict(p), **diag[p.s, p.t]))
    for w, lo, hi in (
        ("full", START, LAST),
        ("recent", RECENT, LAST),
        ("common", START, JOIN),
    ):
        plans = {k: [p for p in ps if lo <= p.t < hi] for k, ps in choices.items()}
        for minute in [False, True] if w == "common" else [False]:
            data = (
                load(parent, minutes, raw, [p for ps in plans.values() for p in ps])
                if minute
                else raw
            )
            rates = {s: dict(f) for s, (_, f) in data.items()}
            modes = MINUTE.copy() if minute else STANDARD.copy()
            if w != "common":
                modes.update(COST)
            for mode, kw in modes.items():
                ref = {}
                for arm in (
                    ARMS
                    if mode in COST
                    else ("guard", "clock", *ARCS, *["omit_" + name for name in ARMS])
                ):
                    name = arm.removeprefix("omit_")
                    ps = [p for p in plans[name] if arm == name or p.s != "RDW"]
                    b = simulate(ps, data, specs, rates, name, lo, hi, kw)
                    if arm != name:
                        require(
                            not b.reasons["gap"]
                            and not any(r["gaps"] for r in b.trades)
                        )
                    for r in b.trades:
                        r["anchor"] = r["pole_time"]
                    k = {
                        "pool": pool,
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    record(tabs, k, b, data, lo, hi)
                    tabs["accounts"][-1].update(
                        gap_pending=b.reasons["gap"],
                        pull=sum(bool(r["attempt"]) for r in b.trades),
                    )
                    if arm in ARCS:
                        for key, prior in ref.items():
                            tabs["changes"].extend(
                                dict(**k, against=key, **v)
                                for v in compare(prior, b.trades)
                            )
                    if arm in ("guard", "clock"):
                        ref[arm] = b.trades
            print(pool, w, list(modes), flush=True)
    dest.mkdir()
    for name in (
        "geometry",
        "trades",
        "accounts",
        "months",
        "days",
        "orders",
        "changes",
    ):
        export(dest / (name + ".csv"), tabs[name])


def main(parent, minutes, dest):
    import shutil
    from tempfile import TemporaryDirectory

    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        folders = [Path(tmp) / k for k in POOLS]
        with ProcessPoolExecutor(3) as pool:
            jobs = [
                pool.submit(job, parent, minutes, dst, k)
                for dst, k in zip(folders, POOLS)
            ]
            for j in jobs:
                j.result()
        for f in sorted(folders[0].glob("*.csv")):
            with (dest / f.name).open("xb") as out:
                for i, folder in enumerate(folders):
                    with (folder / f.name).open("rb") as part:
                        hd = part.readline()
                        if not i:
                            header = hd
                            out.write(hd)
                        else:
                            require(header == hd)
                        shutil.copyfileobj(part, out)
    print(len(loadcsv(dest / "accounts.csv")))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
