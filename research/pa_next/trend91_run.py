"""Independent account for each arm. Event-level cash and order verification."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from cluster89_post import Context
from compare import export
from floor72_run import MAIN
from swing87_engine import Journal, policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_audit import inspect
from tranche90_extra import Protected
from tranche90_run import select, totals
from tranche90_trade import Legs
from trend70_data import day
from trend91_data import load
from trend91_signal import ARMS, check, choose, gap
from triangle88_run import panels
from triangle88_signal import generate
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def external(parent, folder):
    d = load(folder)
    _, changes, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    specs = {s: changes[s] for s in d}
    require(all(r["market"] == "crypto" for r in specs.values()))
    lo, mid, hi = map(day, ["2021-02-01", "2021-07-01", "2022-01-01"])
    ideas = generate(d, specs, rank(d, specs), lo, hi)
    for name, a, b in (("year", lo, hi), ("first", lo, mid), ("second", mid, hi)):
        yield name, d, d, specs, [p for p in ideas if a <= p.t < b], a, b, MAIN


def sources(parent, snapshot, folder, pool):
    if pool == "transfer":
        yield from external(parent, folder)
        return
    for row in panels(parent, snapshot, pool):
        if pool in ("original", "outside") and row[0] == "common":
            break
        if pool == "paired" or row[0] in ("full", "early", "later", "recent", "common"):
            yield row


def simulate(ps, flags, d, specs, rates, lo, hi, kw, arm):
    use = {(p.s, p.t): choose(arm, flags[p.s, p.t]) for p in ps}
    plans = [p for p in ps if use[p.s, p.t]]

    def create(p, rule, tick, sizing):
        if use[p.s, p.t] == "base":
            return Legs(p, rule, tick, sizing, arm="base", levels=None, specs=specs)
        return Protected(
            p, rule, tick, sizing, kind="brake_bank", levels=None, specs=specs
        )

    b = run(
        plans,
        d,
        specs,
        rates,
        policy("clock", plans, kw),
        lo,
        hi,
        trade_type=create,
        book_type=Journal,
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
    for z in b.trades:
        key = z["s"], z["t"]
        z["exit_rule"] = use[key]
        z["confirmed"] = flags[key]
        for k in list(z):
            if k.startswith("ref_"):
                del z[k]
        z["updates"] = z.get("updates", "[]")
        z["gain"] = z["change"] = 0
    row, mo = totals(b)
    del row["retained"], row["gained"]
    for z in b.trades:
        del z["gain"], z["change"]
    row.update(
        positive_loss=sum(z["peak"] > 1e-8 and z["net"] < -1e-8 for z in b.trades),
        routed=sum(z["exit_rule"] == "base" for z in b.trades),
        intact=sum(bool(z["confirmed"]) for z in b.trades),
        updated=sum(z["updates"] != "[]" for z in b.trades),
    )
    close(sum(mo.values()), row["net"])
    require(row["slots"] <= 5)
    return b, row, mo


def trial(parent, snapshot, folder, dest, pool):
    check()
    dest.mkdir()
    ctx = Context()
    tabs = defaultdict(list)
    for w, raw, d, specs, ideas, lo, hi, modes in sources(
        parent, snapshot, folder, pool
    ):
        ps = select(ctx, w, ideas, lo, hi)["tandem"]
        flags = {(p.s, p.t): gap(raw[p.s][0], p.t, p.side) for p in ps}
        require(len(flags) == len(ps))
        if "minute" not in modes:
            tabs["signals"].extend(
                dict(pool=pool, window=w, confirmed=flags[p.s, p.t], **asdict(p))
                for p in ps
            )
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for m, kw in modes.items():
            for arm in ARMS:
                b, row, mo = simulate(ps, flags, d, specs, rates, lo, hi, kw, arm)
                if "minute" in m:
                    require(not row["gaps"] and not b.reasons["gap"])
                h = {"pool": pool, "window": w, "mode": m, "arm": arm}
                count = 0
                for z in b.trades:
                    s = z["s"]
                    count += inspect(
                        dict(strings(z), mode=m, arm=z["exit_rule"]),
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
    pools = (*POOLS, "paired", "transfer")
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=5) as jobs:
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
