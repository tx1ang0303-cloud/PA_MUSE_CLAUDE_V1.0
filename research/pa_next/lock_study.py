"""Paired path audit, continuing paper accounts, entry resets and full equity book stress."""

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import utc
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import resample, validate, verify_positions
from chain_inputs import END, START
from chain_study import FloorBudget, cohorts, cost, iso, load
from compare import export, loadcsv
from depth_extract import DELAYS
from lock_depth import Execution, quotes
from lock_guard import RULES
from verify_minute import require, same
from window_account import run
from window_costs import concentration

MODES = ("staged", *RULES)
FEES = (7, 14, 19)
SCOPES = ("old", "added", "all")


def cash_weeks(records, scope):
    a, b = (
        (utc("2025-02-01") // 1000, utc("2026-01-01") // 1000)
        if scope == "added"
        else (START, END)
    )
    v = np.zeros(1 + (b - a) // 604800)
    for r in records:
        require(a <= r["time"] <= b)
        v[(r["time"] - a) // 604800] += r["change"]
    return v


def paired(trades, back, events, bp):
    rows = []
    for t, z in zip(trades, back, strict=True):
        k = t["key"]
        require(k == z["key"])
        row = dict(
            key=k,
            market=t["market"],
            symbol=t["symbol"],
            signal=t["signal"],
            qty=t["qty"],
            risk=t["risk"],
            net=t["net"],
            peak=z["peak"],
            turned=int(t["net"] < 0 and z["peak"] > 1e-8),
        )
        for rule in RULES:
            e = events[rule][k]
            value = (e["net_r"] - e["cost_r"] * (bp - 7) / 7) * t["risk"]
            row.update(
                {
                    rule: value,
                    rule + "_arm": e["arm_at"],
                    rule + "_at": e["guard_at"],
                    rule + "_exit": e["exit_end"],
                    rule + "_delta": value - t["net"],
                }
            )
        rows.append(row)
    stats = {}
    for rule in RULES:
        diff = lambda r: r[rule + "_delta"]
        stats[rule] = dict(
            turned=sum(r["turned"] for r in rows),
            saved=sum(r["turned"] and r[rule] >= 0 for r in rows),
            improved=sum(diff(r) > 1e-8 for r in rows),
            hurt=sum(diff(r) < -1e-8 for r in rows),
            better=math.fsum(max(0, diff(r)) for r in rows),
            worse=math.fsum(min(0, diff(r)) for r in rows),
            positive_to_loss=sum(r["net"] > 0 and r[rule] < 0 for r in rows),
            same_size=math.fsum(r[rule] for r in rows),
        )
    return rows, stats


def tag(scope, mode, bp, lag=0):
    return f"{scope}_{mode}_{bp}_{lag}"


def execute(src, bank, depth, out):
    out.mkdir()
    periods, pending, events, pools = load(src, bank)
    seq, caps, guards = pools["focus"]
    plans = {p.key: p for p in seq}
    table = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    new = {k for k, r in table.items() if r["cohort"] == "added"}
    starts = []
    results = {}
    series = {}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        shots = quotes(depth, seq, table, tape.meta, events)
        for scope in SCOPES:
            block = [
                p for p in seq if scope == "all" or (p.key in new) == (scope == "added")
            ]
            for bp in FEES:
                for lag in (0, *DELAYS) if scope == "all" else (0,):
                    for mode in MODES:
                        ledger = cost(events[mode], bp)
                        name = tag(scope, mode, bp, lag)
                        for start in (
                            cohorts() if scope == "all" and not lag else [START]
                        ):
                            book = Execution(shots, mode, bp, lag) if lag else None
                            budget = FloorBudget()
                            journal = Journal(tape, periods, bp)
                            t, d, h, c = run(
                                [p for p in block if p.end >= start],
                                tape.meta,
                                caps,
                                guards,
                                pending,
                                ledger,
                                shock=True,
                                budget=budget,
                                journal=journal,
                                execution=book,
                            )
                            cash = validate(
                                t,
                                d,
                                h,
                                budget,
                                journal.entries,
                                plans,
                                tape.meta,
                                "floor",
                            )
                            core = concentration(t)
                            if scope == "all" and not lag:
                                starts.append(
                                    dict(
                                        start=iso(start),
                                        mode=mode,
                                        bp=bp,
                                        **core,
                                        **cash,
                                        slots=c["peak_slots"],
                                    )
                                )
                            if start != START:
                                continue
                            times, nav, back, risk = verify_positions(
                                t, events[mode], tape, periods, bp, journal.entries
                            )
                            change = cash_weeks(journal.entries, scope)
                            same(change.sum(), core["net"])
                            series[name] = change
                            z = dict(
                                **core,
                                **risk,
                                **cash,
                                counts=c,
                                **resample(change),
                                trim=sum(bool(e["trim"]) for e in t),
                                min_trade=min([e["net"] for e in t] + [0.0]),
                                arm=sum(bool(e.get("arm_at")) for e in t),
                                protected_early=sum(bool(e.get("guard_at")) for e in t),
                                markets={
                                    m: concentration([e for e in t if e["market"] == m])
                                    for m in ("crypto", "stock")
                                },
                                added=concentration([e for e in t if e["key"] in new]),
                                reasons=Counter(e["reason"] for e in t),
                            )
                            if mode == "staged" and not lag:
                                comparison, z["paired"] = paired(t, back, events, bp)
                                export(out / (name + "_pairs.csv"), comparison)
                            elif mode != "staged":
                                z["difference"] = resample(
                                    change - series[tag(scope, "staged", bp, lag)]
                                )
                            results[name] = z
                            fields = "key symbol market signal side risk qty margin entry_time entry initial_stop stop first half trim trim_px target exit_end final_px reason net".split()
                            fills = [{f: e[f] for f in fields} for e in t]
                            for kind, values in [
                                ("trades", fills),
                                ("orders", d),
                                ("cash", budget.values),
                                ("book", journal.entries),
                                ("limits", budget.rows),
                                ("slots", h),
                                ("peaks", back),
                                (
                                    "weeks",
                                    [
                                        dict(week=i, cash=x)
                                        for i, x in enumerate(change)
                                    ],
                                ),
                            ]:
                                export(out / (name + "_" + kind + ".csv"), values)
                            if book:
                                export(out / (name + "_quotes.csv"), book.log)
                            if bp == 14:
                                print(
                                    name,
                                    len(t),
                                    round(core["net"], 4),
                                    risk["positive_to_loss"],
                                    round(risk["dd_cash"], 4),
                                    flush=True,
                                )
    export(out / "starts.csv", starts)
    (out / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=1))
    return results


if __name__ == "__main__":
    import sys

    execute(*map(Path, sys.argv[1:]))
