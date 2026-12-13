"""Position-size sensitivity. Closed snapshots only. Never configure a trading account."""

import sys
from contextlib import ExitStack
from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np

from analog_study import (
    FloorBudget,
    Journal,
    cost,
    depth_execution,
    quotes,
    run,
    validate,
    verify_book,
    verify_positions,
)
from attempt_pool import SPAN, Union, join
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from level_study import MODES, RULES, create, select
from paper_size import PaperSize
from recent_inputs import END, LEFT, rd
from recent_replay import PERIODS, pick
from session_setup import WINDOWS
from verify_minute import require, same
from wave_pool import calendar


def execute(db, tape, v, size, begin, finish, bp, book=None, lag=0, limits=None):
    budget = FloorBudget()
    budget.paper_size = size
    journal = Journal(tape, db.series, bp)
    seq = [p for p in v.seq if begin <= p.end < finish]
    ref = v.entries
    simulate = None
    if lag:
        shots, lookup = book
        simulate, engines, ref = depth_execution(
            tape, db, v, shots, bp, lag, MODES, (begin, finish), True
        )

    def trace(now, block, held, capital, constrained):
        if limits is None:
            return
        from account import amounts

        for p in block:
            cap = constrained[p.key]
            lot = amounts(p, tape.meta[p.symbol], capital, notional=cap, sizing=size)
            limits.append(
                dict(
                    profile=size.name,
                    key=p.key,
                    cap=cap,
                    can_split=int(lot is not None),
                    **budget.rows[-1],
                )
            )

    t, d, h, c = run(
        seq,
        tape.meta,
        db.caps,
        db.guards,
        db.pending,
        cost(v.entries, bp),
        shock=True,
        budget=budget,
        journal=journal,
        execution=simulate,
        observe=trace,
    )
    check = validate(t, d, h, budget, journal.entries, db.plans, tape.meta, "floor")
    require(
        c["peak_slots"] <= 5
        and check["max_single"] <= size.single + 1e-8
        and check["max_total"] <= 0.01250001
    )
    clock, nav, _, risk = verify_positions(
        t, ref, tape, db.series, bp, journal.entries, bounds=(begin, finish)
    )
    if lag:
        for m, engine in engines.items():
            verify_book(
                d, [r for r in t if v.modes[r["key"]] == m], engine.log, lookup, m, lag
            )
    upto = nav[clock <= finish]
    change = float(upto[-1] - 500)
    open_count = sum(x["exit_end"] > finish for x in t)
    if open_count:
        for key in ("cash_high", "cash_dd", "back", "breaches"):
            check[key] = None
    if not open_count:
        same(change, fsum(x["net"] for x in t))
    return dict(
        profile=size.name,
        single=size.single,
        nominal=size.nominal,
        fee=bp,
        lag=lag,
        orders=len(d),
        fills=len(t),
        stock=sum(x["market"] == "stock" for x in t),
        open_count=open_count,
        net=change,
        pct=change / 5,
        dd=float(max(np.maximum.accumulate(upto) - upto)),
        max_amount=max([float(x["margin"]) for x in t] + [0.0]),
        worst=min([float(x["net"]) for x in t if x["exit_end"] <= finish] + [0.0]),
        wins=sum(x["net"] > 0 and x["exit_end"] <= finish for x in t),
        peak_slots=c["peak_slots"],
        blocked=c.get("below_minimum", 0),
        reversed=None if open_count else risk["positive_to_loss"],
        **check,
    ), t


def recent(data, prior, dest):
    windows = WINDOWS["late"]
    rows = []
    orders = []
    audits = []
    baseline = {
        (r["period"], r["rule"], int(r["side_bps"])): r
        for r in loadcsv(prior / "cash_review.csv")
    }
    try:
        WINDOWS["late"] = (LEFT - 7200, END)
        with StudyTape(data) as tape:
            db = create(tape, data)
            db.source = rd(data / "origins.json")
            db.bounds = PERIODS
            shots = quotes(
                prior / "evidence/depth.json",
                list(db.plans.values()),
                db.table,
                tape.meta,
                db.events,
                rules=MODES,
                rollover=True,
            )
            lookup = {
                (k, m, l, t): z for (k, m, l), a in shots.items() for t, z in a.items()
            }
            for n, (start, end) in PERIODS.items():
                for m in RULES:
                    v = pick(db, n, m)
                    for size in PaperSize:
                        for fee, lag in [
                            (7, 0),
                            (14, 0),
                            (19, 0),
                            (14, 50),
                            (14, 250),
                            (14, 1000),
                        ]:
                            trace = [] if (n, fee, lag) == ("rolling", 14, 0) else None
                            r, trades = execute(
                                db,
                                tape,
                                v,
                                size,
                                start,
                                end,
                                fee,
                                (shots, lookup),
                                lag,
                                trace,
                            )
                            if trace is not None:
                                audits.extend(dict(rule=m, **a) for a in trace)
                            require(not r["open_count"])
                            if size == PaperSize.CURRENT and not lag:
                                prev = baseline[n, m, fee]
                                same(prev["net"], r["net"])
                                same(prev["drawdown"], r["dd"])
                                require(int(prev["n"]) == r["fills"])
                            rows.append(dict(period=n, rule=m, **r))
                            if fee == 14 and lag == 0:
                                for x in trades:
                                    orders.append(
                                        dict(
                                            period=n,
                                            rule=m,
                                            profile=size.name,
                                            **{
                                                k: x[k]
                                                for k in (
                                                    "key",
                                                    "entry_time",
                                                    "exit_end",
                                                    "qty",
                                                    "margin",
                                                    "risk",
                                                    "net",
                                                    "entry",
                                                    "initial_stop",
                                                    "stop",
                                                    "half",
                                                    "target",
                                                    "reason",
                                                )
                                            },
                                        )
                                    )
    finally:
        WINDOWS["late"] = windows
    export(dest / "sizes.csv", rows)
    export(dest / "fills.csv", orders)
    export(dest / "budgets.csv", audits)
    print("recent", len(rows), flush=True)


def historical(data, monthly, dest):
    previous = {(r["rule"], r["start"]): r for r in loadcsv(monthly / "monthly.csv")}
    starts = calendar("all")[1:]
    rows = []
    with ExitStack() as stack:

        def source(name):
            tape = stack.enter_context(StudyTape(data / name))
            tape.prices = lru_cache(None)(tape._fetch)
            return tape, create(tape, data / name)

        a, x = source("inputs")
        b, y = source("extra")
        c, z = source("broad")
        db = join(join(x, y), z)
        tape = Union(Union(a, b), c)
        for m in RULES:
            v = select(db, "all", m)
            for start, finish in zip(starts, starts[1:] + [SPAN[1]], strict=True):
                for size in PaperSize:
                    r, _ = execute(db, tape, v, size, start, finish, 14)
                    if size == PaperSize.CURRENT:
                        gold = previous[m, iso(start)]
                        same(gold["fresh"], r["net"])
                        require(int(gold["fills"]) == r["fills"])
                    rows.append(dict(rule=m, start=iso(start), **r))
    export(dest / "months.csv", rows)
    print("historical", len(rows), flush=True)


if __name__ == "__main__":
    data, tape, prior, monthly, out = map(Path, sys.argv[1:])
    out.mkdir()
    recent(tape, prior, out)
    historical(data, monthly, out)
