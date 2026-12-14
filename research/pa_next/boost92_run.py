"""Independent account for each arm. Event-level cash and order verification."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from boost92_data import load as annual
from boost92_size import ARMS, Account, check
from boost92_trade import Position
from cluster89_post import Context
from compare import export
from floor72_run import MAIN
from swing87_engine import policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_audit import inspect
from tranche90_run import select, totals
from trend70_data import day
from trend91_run import sources as old
from triangle88_signal import generate
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def sources(parent, snapshot, folder, pool):
    if pool != "annual":
        yield from old(parent, snapshot, folder / "external", pool)
        return
    d = annual(folder / "year22")
    _, changes, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    specs = {s: changes[s] for s in d}
    lo, mid, hi = map(day, ["2022-01-01", "2022-07-01", "2023-01-01"])
    ideas = generate(d, specs, rank(d, specs), lo, hi)
    for name, a, b in (("year", lo, hi), ("first", lo, mid), ("second", mid, hi)):
        yield name, d, d, specs, [p for p in ideas if a <= p.t < b], a, b, MAIN


def simulate(plans, d, specs, rates, lo, hi, kw, arm):
    create = partial(Position, arm=arm, specs=specs)
    b = run(
        plans,
        d,
        specs,
        rates,
        policy("clock", plans, kw),
        lo,
        hi,
        trade_type=create,
        book_type=Account,
    )
    log = [strings(z) for z in b.log]
    checked_decisions(
        [strings(z) for z in b.decisions.values()],
        log,
        {(p.s, p.t): p for p in plans},
        kw,
        d,
        hi,
    )
    orders(log, len(b.trades))
    row, mo = totals(b)
    row.update(
        positive_loss=sum(z["peak"] > 1e-8 and z["net"] < -1e-8 for z in b.trades),
        proposed=sum(z["add_signal"] > 0 for z in b.trades),
        additions=sum(z["add_units"] > 0 for z in b.trades),
        leg_win=sum(z["add_net"] > 1e-8 for z in b.trades),
        add_loss=sum(z["add_units"] > 0 and z["net"] < -1e-8 for z in b.trades),
        tested=sum(z["tested"] > 0 for z in b.trades),
        no_size=sum(z["tested"] > 0 and not z["add_signal"] for z in b.trades),
        negative_add=sum(min(0, z["add_net"]) for z in b.trades),
        volume=sum(z["add_units"] * z["add_entry"] for z in b.trades),
    )
    close(sum(mo.values()), row["net"])
    require(row["slots"] <= 5)
    return b, row, mo


def original(z, m):
    core = dict(strings(z), mode=m, arm="brake_bank")
    for k in ("net", "fees", "gross", "funding", "back", "peak"):
        core[k] = core["core_" + k]
    del core["gain"]
    return core


def trial(parent, snapshot, folder, dest, pool):
    check()
    dest.mkdir()
    ctx = Context()
    tabs = defaultdict(list)
    for w, raw, d, specs, ideas, lo, hi, modes in sources(
        parent, snapshot, folder, pool
    ):
        ps = select(ctx, w, ideas, lo, hi)["tandem"]
        if "minute" not in modes:
            tabs["signals"].extend(dict(pool=pool, window=w, **asdict(p)) for p in ps)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for m, kw in modes.items():
            for arm in ARMS:
                b, row, mo = simulate(ps, d, specs, rates, lo, hi, kw, arm)
                if "minute" in m:
                    require(not row["gaps"] and not b.reasons["gap"])
                h = {"pool": pool, "window": w, "mode": m, "arm": arm}
                count = 0
                for z in b.trades:
                    s = z["s"]
                    count += inspect(
                        original(z, m),
                        specs[s],
                        raw[s][0],
                        d[s],
                        {},
                    )
                tabs["accounts"].append(dict(**h, **row, checks=count))
                tabs["trades"].extend({**h, **z} for z in b.trades)
                tabs["months"].extend(dict(**h, month=k, net=v) for k, v in mo.items())
                tabs["days"].extend({**h, **v} for v in b.days)
                tabs["orders"].extend(
                    {**h, "base": "", "risk": "", "reserve": "", "nominal": "", **z}
                    for z in b.log
                )
        print(pool, w, flush=True)
    for name, seq in tabs.items():
        export(dest / (name + ".csv"), seq)


def main(parent, snapshot, folder, dest):
    dest.mkdir()
    pools = (*POOLS, "paired", "transfer", "annual")
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=6) as jobs:
            tasks = [
                jobs.submit(trial, parent, snapshot, folder, sub, pool)
                for pool, sub in zip(pools, dirs)
            ]
            for job in tasks:
                job.result()
        for path in sorted(dirs[0].glob("*.csv")):
            with (dest / path.name).open("xb") as f:
                for i, sub in enumerate(dirs):
                    with (sub / path.name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(header == z.readline())
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
