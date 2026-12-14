"""Independent account for each arm. Event-level cash and order verification."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from cluster89_post import Context
from compare import export
from edge93_run import sources as earlier
from edge93_signal import Account, choose, delayed, draft
from floor72_run import MAIN
from lock94_data import load as transfer
from lock94_trade import ARMS, Lock, check
from swing87_engine import policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_audit import inspect
from tranche90_run import select, totals
from trend70_data import day
from triangle88_signal import generate
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def sources(parent, snapshot, folder, pool):
    if pool != "fresh":
        yield from earlier(parent, snapshot, folder, pool)
        return
    d = transfer(folder / "year24")
    _, all_specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    specs = {s: all_specs[s] for s in d}
    lo, mid, hi = map(day, ["2024-01-01", "2024-07-01", "2025-01-01"])
    ideas = generate(d, specs, rank(d, specs), lo, hi)
    for w, x, y in (("year", lo, hi), ("first", lo, mid), ("second", mid, hi)):
        yield w, d, d, specs, [p for p in ideas if x <= p.t < y], x, y, MAIN


def simulate(plans, d, specs, rates, lo, hi, kw, arm):
    create = partial(Lock, style=arm, specs=specs)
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
    for z in b.trades:
        z["gain"] = z["change"] = 0.0
    row, mo = totals(b)
    del row["gained"], row["retained"]
    for z in b.trades:
        del z["gain"], z["change"]
    row["positive_loss"] = sum(t["peak"] > 1e-8 and t["net"] < -1e-8 for t in b.trades)
    close(sum(mo.values()), row["net"])
    require(row["slots"] <= 5)
    return b, row, mo


def main_case(pool, w, mode):
    if (pool, w) == ("joint", "common"):
        return "minute" in mode
    return mode in ("base", "stress") and (pool, w) in {
        ("joint", "full"),
        ("joint", "recent"),
        ("transfer", "year"),
        ("annual", "year"),
        ("annual", "second"),
        ("next", "year"),
        ("fresh", "year"),
    }


def fixed_path(ref, trades, style, d, specs, rates, plans, hi, opts):
    # Exact fill replay on reference size. If the same setup and quantity
    # already ran, its exit is independent of all other live orders.
    signals = {(p.s, p.t): p for p in plans}
    actual = {(r["s"], r["t"]): r for r in trades}
    rule = policy("clock", plans, opts)
    for base in ref:
        s, t = base["s"], base["t"]
        z = actual.get((s, t))
        if z is None or z["lots"] != base["lots"]:
            size = tuple(base[k] for k in ("lots", "u", "risk", "nominal"))
            a = d[s][0]
            ix = int(a[:, 0].searchsorted(t))
            pos = Lock(
                signals[s, t],
                rule,
                float(specs[s]["tickSz"]),
                size,
                style=style,
                specs=specs,
            )
            for j in range(t, hi, rule.bar):
                live = ix < len(a) and a[ix, 0] == j
                pos.step(
                    j, a[ix] if live else None, rates[s].get(j, 0.0), j + rule.bar == hi
                )
                ix += int(live)
                if pos.tag:
                    break
            z = pos.ledger()
        require(
            all(
                base[k] == z[k]
                for k in ("start", "fill", "u", "stop", "lots", "side", "t")
            )
        )
        require(z["end"] <= base["end"])
        yield z


def trial(parent, snapshot, folder, dest, pool):
    check()
    dest.mkdir()
    ctx = Context()
    tabs = defaultdict(list)
    for w, raw, d, specs, ideas, lo, hi, modes in sources(
        parent, snapshot, folder, pool
    ):
        original = select(ctx, w, ideas, lo, hi)["tandem"]
        ps = [draft(p, raw[p.s][0]) for p in original]
        rates = {s: dict(f) for s, (_, f) in d.items()}
        baseline = {}
        for arm in ARMS:
            entries = choose(ps, raw, specs, hi, "bank")
            for m, kw in modes.items():
                opts = dict(kw)
                plans = (
                    [q for p in entries if (q := delayed(p, raw[p.s][0], hi))]
                    if opts.pop("delay", 0)
                    else entries
                )
                b, row, mo = simulate(plans, d, specs, rates, lo, hi, opts, arm)
                if "minute" in m:
                    require(not row["gaps"] and not b.reasons["gap"])
                h = {"pool": pool, "window": w, "mode": m, "arm": arm}
                count = 0
                for z in b.trades:
                    s = z["s"]
                    count += inspect(
                        dict(strings(z), mode=m, arm="brake_bank"),
                        specs[s],
                        raw[s][0],
                        d[s],
                        {},
                    )
                if arm == "bank":
                    baseline[m] = b.trades
                if main_case(pool, w, m):
                    log = fixed_path(
                        baseline[m], b.trades, arm, d, specs, rates, plans, hi, opts
                    )
                    tabs["fixed"].extend({**h, **z} for z in log)
                tabs["signals"].extend({**h, **asdict(p)} for p in plans)
                tabs["accounts"].append(
                    dict(
                        **h,
                        **row,
                        checks=count,
                        original=len(ps),
                        eligible=len(entries),
                        sent=len(plans),
                    )
                )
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
    pools = (*POOLS, "paired", "transfer", "annual", "next", "fresh")
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=5) as jobs:
            tasks = [
                jobs.submit(trial, parent, snapshot, folder, sub, pool)
                for pool, sub in zip(pools, dirs)
            ]
            for job in tasks:
                job.result()
        for path in sorted((Path(tmp) / "joint").glob("*.csv")):
            with (dest / path.name).open("xb") as f:
                for i, sub in enumerate([p for p in dirs if (p / path.name).is_file()]):
                    with (sub / path.name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(header == z.readline())
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
