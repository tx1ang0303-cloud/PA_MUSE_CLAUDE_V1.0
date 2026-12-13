"""Full offline accounts and historical evidence, including unfilled intents."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from allocation import quality
from analog import MODES, NAMES, RULES, acceptable, feature, outcome, predict
from balance_study import StudyTape
from chain_inputs import END
from compare import export, loadcsv
from legs_inputs import rates
from payoff_study import ranking
from regime_study import replay
from retest_source import DATES
from retest_study import FEES, reservation
from safety import exposure
from verify_minute import require, same

BOUNDS = dict(DATES, late=(DATES["late"][0], END))


def collect(src, tape):
    rows = loadcsv(src / "plans.csv")
    table = {r["key"]: r for r in rows}
    require(len(rows) == len(table))
    plans = {k: ranking(r, "floor") for k, r in table.items()}
    series = {k: r["series"] for k, r in table.items()}
    pending = {}
    events = {m: {} for m in MODES}
    results = {m: {} for m in MODES}
    patterns = []
    windows = {}
    for k, p in plans.items():
        r = table[k]
        a, f = tape.prices(series[k], p.symbol)
        i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
        w = windows[k] = a[i:j]
        require(np.array_equal(w[:, 0], np.arange(p.end - 900, p.expiry, 60)))
        v = feature(p, r["source"], r["family"], w[:15], owner="system")
        if v:
            patterns.append(v)
        z, arm = reservation(p, w, False)
        require(z.cap >= 90 and arm == p.end)
        pending[k] = z
        for m in MODES:
            e = None
            if z.hit:
                e = replay(
                    p,
                    r,
                    tape.meta,
                    {p.symbol} if int(r["hold"]) else set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    overlay="staged",
                    not_before=arm,
                    net_guard="trail" if m == "early" else None,
                )
            if e:
                require(
                    e["entry_time"] == z.hit
                    and not e["missing"]
                    and e["exit_end"] <= BOUNDS[r["sample"]][1]
                )
                events[m][k] = e
            results[m][k] = outcome(p, e)
    require(events["plain"].keys() == events["early"].keys())
    return SimpleNamespace(
        table=table,
        plans=plans,
        series=series,
        pending=pending,
        events=events,
        patterns=patterns,
        windows=windows,
        results=results,
        caps={k: v.cap for k, v in pending.items()},
        guards={
            (p.end, *exposure(p.market, p.symbol, p.side)): 2 for p in plans.values()
        },
    )


from chain_cash import Journal
from chain_check import resample, validate, verify_positions
from chain_study import FloorBudget, cohorts, cost, iso
from depth_extract import DELAYS
from entry_study import FIELDS, weekly
from entry_verify import loss_groups
from lock_audit import verify_book
from lock_depth import Execution, quotes
from retest_study import starts as previous_starts
from window_account import run
from window_costs import concentration


def starts(n):
    return cohorts() if n == "late" else previous_starts(n)


def calibrate(db, out=None):
    db.grades = predict(db.patterns, db.results)
    if out is None:
        return
    out.mkdir(parents=True)
    observations = []
    for k, p in db.plans.items():
        r = db.table[k]
        for m in MODES:
            value = db.grades[m].get(k)
            observations.append(
                dict(
                    sample=r["sample"],
                    key=k,
                    time=p.end,
                    market=p.market,
                    source=r["source"],
                    setup=r["family"],
                    score=quality(p),
                    mode=m,
                    members=" ".join(value.members) if value else "",
                    latest=value.latest if value else "",
                    filled=value.filled if value else "",
                    net=value.net if value else "",
                    stress=value.stress if value else "",
                    debit=value.debit if value else "",
                    bad=value.bad if value else "",
                    robust=value.robust if value else "",
                    **{
                        "actual_" + field: v
                        for field, v in asdict(db.results[m][k]).items()
                    },
                )
            )
    export(out / "forecast.csv", observations)
    (out / "events.json").write_text(json.dumps(db.events, allow_nan=False))


def select(db, n, rule):
    choices = {}
    grades = {}
    seq = []
    entries = {}
    seen = Counter(
        (p.symbol, p.end) for k, p in db.plans.items() if db.table[k]["sample"] == n
    )
    for k, p in db.plans.items():
        r = db.table[k]
        if r["sample"] != n:
            continue
        if rule not in ("trend", "retest") and seen[p.symbol, p.end] != 1:
            continue
        m = acceptable(p, r["source"], rule, db.grades)
        if not m:
            continue
        choices[k] = m
        seq.append(p)
        if k in db.grades[m]:
            grades[p] = db.grades[m][k]
        if k in db.events[m]:
            entries[k] = db.events[m][k]

    def priority(p):
        g = grades.get(p)
        field = {"rank": "net", "net": "net", "stress": "stress"}.get(rule, "robust")
        return (-(getattr(g, field) if g else 0), -quality(p), p.symbol)

    return SimpleNamespace(
        seq=seq,
        modes=choices,
        entries=entries,
        grades=grades,
        rank=priority if rule in RULES[4:] else None,
    )


def account(
    db,
    tape,
    v,
    bp,
    start,
    *,
    handler=None,
    execution=None,
    observe=None,
    paired_depth=False,
):
    budget = FloorBudget()
    journal = Journal(tape, db.series, bp)
    batch = [p for p in v.seq if p.end >= start]
    t, d, h, c = run(
        batch,
        tape.meta,
        db.caps,
        db.guards,
        getattr(v, "pending", db.pending),
        cost(v.entries, bp),
        shock=True,
        budget=budget,
        journal=journal,
        arrivals_test=handler,
        paired_depth=paired_depth,
        observe=observe,
        execution=execution,
        rank_key=None if handler else v.rank,
    )
    money = validate(t, d, h, budget, journal.entries, db.plans, tape.meta, "floor")
    require(
        c["peak_slots"] <= 5
        and money["max_single"] <= 0.002500001
        and money["max_total"] <= 0.012500001
        and not c.get("pending_across_batches", 0)
    )
    return t, d, h, c, money, journal.entries


def run_one(
    n,
    tape,
    db,
    folder,
    *,
    rules=RULES,
    selector=select,
    reference=None,
    estimate=resample,
):
    bounds = getattr(db, "bounds", BOUNDS)[n]
    restarts = getattr(db, "starts", starts)(n)
    d = folder / n
    d.mkdir(parents=True)
    report = {}
    rolls = []
    base = {}
    for label in rules:
        v = selector(db, n, label)
        export(
            d / (label + "_plans.csv"),
            [
                dict(key=p.key, mode=v.modes[p.key])
                for p in sorted(
                    v.seq,
                    key=lambda p: (
                        p.end,
                        v.rank(p) if v.rank else (-quality(p), p.symbol),
                    ),
                )
            ],
        )
        for bp in FEES:
            for start in restarts:
                t, orders, h, c, money, cash = account(db, tape, v, bp, start)
                basic = concentration(t)
                rolls.append(
                    dict(
                        rule=label,
                        fee=bp,
                        start=iso(start),
                        **basic,
                        **money,
                        slots=c["peak_slots"],
                    )
                )
                if start != bounds[0]:
                    continue
                _, _, peaks, risk = verify_positions(
                    t, v.entries, tape, db.series, bp, cash, bounds=bounds
                )
                w = weekly(cash, bounds)
                same(w.sum(), basic["net"])
                # Paired intervals are filled after all policies have run.
                base[label, bp] = w
                key = f"{label}_{bp}"
                report[key] = dict(
                    **basic,
                    **risk,
                    **money,
                    **estimate(w),
                    signals=len(v.seq),
                    counts=c,
                    early=sum(v.modes[x["key"]] == "early" for x in t),
                    trim=sum(bool(x["trim"]) for x in t),
                    worst=min([x["net"] for x in t] + [0]),
                    streak=max([x["streak"] for x in loss_groups(t)] + [0]),
                    markets={
                        m: concentration([x for x in t if x["market"] == m])
                        for m in ("crypto", "stock")
                    },
                )
                for tag, a in [
                    (
                        "trades",
                        [
                            dict(**{f: r[f] for f in FIELDS}, mode=v.modes[r["key"]])
                            for r in t
                        ],
                    ),
                    ("orders", orders),
                    ("slots", h),
                    ("cash", cash),
                    ("peaks", peaks),
                    ("weeks", [dict(i=i, net=x) for i, x in enumerate(w)]),
                ]:
                    export(d / (key + "_" + tag + ".csv"), a)
                if bp == 14:
                    print(
                        n, key, len(v.seq), len(t), round(basic["net"], 4), flush=True
                    )
    for (label, bp), w in base.items():
        ref = reference(label) if reference else "union"
        report[f"{label}_{bp}"]["paired"] = estimate(w - base[ref, bp])
    export(d / "starts.csv", rolls)
    (d / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=1))


def depth_execution(tape, db, v, shots, bp, lag, modes, bounds, rollover):
    engines = {
        m: Execution(shots, m, bp, lag, rules=modes, rollover=rollover) for m in modes
    }
    reference = dict(v.entries)

    def simulate(p, e, qty):
        result = engines[v.modes[p.key]](p, e, qty)
        if result and result["exit_end"] != e["exit_end"]:
            # Only a final fill can move. Never silently skip a settlement.
            _, funding = tape.prices(db.series[p.key], p.symbol)
            require(
                rollover
                and result["exit_end"] == e["exit_end"] + 60 <= bounds[1]
                and not (funding[:, 0] == e["exit_end"]).any()
            )
            reference[p.key] = dict(reference[p.key], exit_end=result["exit_end"])
        return result

    return simulate, engines, reference


def stock(
    tape, db, src, folder, *, rules=RULES, selector=select, modes=MODES, sample="late"
):
    dest = folder / ("stock" if sample == "late" else "stock_" + sample)
    bounds = getattr(db, "bounds", BOUNDS)[sample]
    rollover = getattr(db, "rollover", False)
    dest.mkdir()
    shots = quotes(
        src / "depth.json",
        list(db.plans.values()),
        db.table,
        tape.meta,
        db.events,
        rules=modes,
        rollover=rollover,
    )
    lookup = {
        (k, m, l, t): z for (k, m, l), runs in shots.items() for t, z in runs.items()
    }
    rows = []
    for label in rules:
        v = selector(db, sample, label)
        for bp in FEES:
            for lag in DELAYS:
                simulate, engines, reference = depth_execution(
                    tape, db, v, shots, bp, lag, modes, bounds, rollover
                )
                t, d, h, c, money, cash = account(
                    db, tape, v, bp, bounds[0], execution=simulate
                )
                _, _, _, risk = verify_positions(
                    t, reference, tape, db.series, bp, cash, bounds=bounds
                )
                log = []
                for m, engine in engines.items():
                    subset = [r for r in t if v.modes[r["key"]] == m]
                    verify_book(d, subset, engine.log, lookup, m, lag)
                    log.extend(dict(path=m, **r) for r in engine.log)
                key = f"{label}_{bp}_{lag}"
                export(dest / (key + "_quotes.csv"), log)
                export(
                    dest / (key + "_trades.csv"), [{f: r[f] for f in FIELDS} for r in t]
                )
                rows.append(
                    dict(
                        label=label,
                        fee=bp,
                        lag=lag,
                        **concentration(t),
                        **risk,
                        **money,
                        equity=sum(r["market"] == "stock" for r in t),
                        rejected=c.get("book_reject", 0),
                    )
                )
    export(dest / "sensitivity.csv", rows)
    print(len(rows), "depth scenarios")


if __name__ == "__main__":
    import sys

    folder, output, *actions = sys.argv[1:]
    src = Path(folder)
    dest = Path(output)
    with StudyTape(src) as tape:
        db = collect(src, tape)
        calibrate(
            db, dest / "evidence" if not actions or "evidence" in actions else None
        )
        for n in actions or (*NAMES, "stock"):
            if n == "stock":
                stock(tape, db, src, dest)
            elif n == "evidence":
                continue
            elif n in NAMES:
                run_one(n, tape, db, dest)
            else:
                raise ValueError(n)
