"""Shared offline replay. The default PA29 suite varies entries. PA30 supplies alternative exits."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import utc
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import resample, validate, verify_positions
from chain_inputs import END as OLD_END
from chain_inputs import START as OLD_START
from chain_study import FloorBudget, cohorts, cost, iso, load
from compare import export, loadcsv
from depth_extract import DELAYS
from entry_rules import POLICIES, Pause
from entry_sources import END, START
from entry_verify import check_pause, evidence
from lock_depth import Execution, quotes
from verify_minute import require, same
from window_account import run
from window_costs import concentration

FEES = (7, 14, 19)
FIELDS = "key symbol market signal side risk qty margin entry_time entry initial_stop stop first half trim trim_px target exit_end final_px reason net".split()


def starts(fresh, bridge=False):
    if bridge:
        require(fresh)
        return [
            utc(f"{y}-{m:02d}-01") // 1000
            for y in (2023, 2024)
            for m in range(1, 13)
            if (2023, 7) <= (y, m) <= (2024, 6)
        ]
    if not fresh:
        return cohorts()
    return [START] + [
        utc(f"{y}-{m:02d}-01") // 1000
        for y in (2022, 2023)
        for m in range(1, 13)
        if (2022, 5) <= (y, m) <= (2023, 6)
    ]


def weekly(records, bounds):
    a, b = bounds
    v = np.zeros(1 + (b - a) // 604800)
    for r in records:
        require(a <= r["time"] <= b)
        v[(r["time"] - a) // 604800] += r["change"]
    return v


def attribution(before, after):
    old = {x["key"]: x["net"] for x in before}
    new = {x["key"]: x["net"] for x in after}
    omitted = sorted(old.keys() - new.keys())
    added = sorted(new.keys() - old.keys())
    shared = sorted(old.keys() & new.keys())
    delta = math.fsum(new.values()) - math.fsum(old.values())
    avoided = -math.fsum(min(old[k], 0.0) for k in omitted)
    missed = math.fsum(max(old[k], 0.0) for k in omitted)
    weight = math.fsum(new[k] - old[k] for k in shared)
    extra = math.fsum(new[k] for k in added)
    same(delta, avoided - missed + weight + extra)
    return dict(
        delta=delta,
        skipped=len(omitted),
        new=len(added),
        shared=len(shared),
        avoided=avoided,
        missed=missed,
        weight=weight,
        extra=extra,
    )


def simulate(
    src,
    bank,
    out,
    *,
    depth=None,
    alternatives=None,
    timing=None,
    impulse=False,
    follow=False,
    reach=False,
):
    require(not reach or follow)
    require(not follow or (timing is not None and not impulse and alternatives is None))
    fresh = depth is None
    periods, pending, events, pools = load(src, bank)
    seq, caps, guards = pools["focus"]
    bridge = bool(seq and periods[seq[0].key] == "bridge")
    require(
        seq
        and (not bridge or ((impulse or follow) and fresh))
        and all(
            (periods[p.key] in ("bridge", "historic")) == fresh
            and (periods[p.key] == "bridge") == bridge
            for p in seq
        )
    )
    plans = {p.key: p for p in seq}
    rows = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    bounds = (START, END) if fresh else (OLD_START, OLD_END)
    policies = POLICIES
    book_rules = ("staged", "instant", "reject")
    if impulse:
        from impulse import POLICIES as PRESSURE
        from impulse import evidence as pressure

        require(timing is None and alternatives is None)
        policies = PRESSURE
        book_rules = ("staged",)
        if bridge:
            from bridge_sources import END as upper
            from bridge_sources import START as lower

            bounds = (lower, upper)
    timings = None
    if timing is not None:
        if follow:
            from follow import POLICIES as ENTRY_TIMES

            if bridge:
                from bridge_sources import END as upper
                from bridge_sources import START as lower

                bounds = (lower, upper)
        else:
            from timing import POLICIES as ENTRY_TIMES
        from timing_bank import prepared

        require(alternatives is None)
        timings, paths, states = prepared(src, bank, timing, follow=follow)
        require(
            paths["focus"] == {k: v for k, v in events["staged"].items() if k in plans}
        )
        require(
            timings["focus"] == plans
            and all(states["focus"][k] == pending[k] for k in plans)
        )
        policies = book_rules = ENTRY_TIMES
        if reach:
            from reach import ACCOUNT, bound, grades_for

            policies = tuple(ACCOUNT)
        events = paths
    if alternatives is not None:
        from harvest import MODES

        policies = book_rules = MODES
        drive = {
            r["key"]: int(r["strong"]) for r in loadcsv(alternatives / "drive.csv")
        }
        require(drive.keys() == plans.keys() and set(drive.values()) <= {0, 1})
        paths = json.loads((alternatives / "events.json").read_text())
        require(set(paths) == set(MODES))
        baseline = {k: v for k, v in events["staged"].items() if k in plans}
        require(
            paths["staged"] == baseline
            and all(v.keys() == baseline.keys() for v in paths.values())
        )
        events = paths
    out.mkdir()
    results = {}
    rolling = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        if reach:
            grades = grades_for(tape, seq, periods)
            export(out / "evidence.csv", [e.export() for e in grades.values()])
        elif timings is not None:
            (out / "evidence.csv").write_bytes((timing / "decisions.csv").read_bytes())
        else:
            grades = (
                pressure(src, seq, periods)
                if impulse
                else evidence(src, seq, periods, tape.meta)
            )
            export(
                out / "evidence.csv",
                [
                    e.export()
                    if alternatives is None
                    else dict(e.export(), strong=drive[e.key])
                    for e in grades.values()
                ],
            )
        if not fresh:
            shots = quotes(
                depth, seq, rows, tape.meta, events, rules=book_rules, timing=timings
            )
        for bp in FEES:
            for lag in (0,) if fresh else (0, *DELAYS):
                for policy in policies:
                    mode = (
                        policy
                        if alternatives is not None or timings is not None
                        else "staged"
                    )
                    if reach:
                        mode, gate = ACCOUNT[policy]
                    ledger = cost(events[mode], bp)
                    if timings is not None:
                        plans = timings[mode]
                        subset = list(plans.values())
                        if reach:
                            subset = [p for p in subset if bound(p, grades).allow(gate)]
                        pending = states[mode]
                    else:
                        subset = (
                            seq
                            if alternatives is not None
                            else [p for p in seq if grades[p.key].allow(policy)]
                        )
                    if policy == "drive":
                        subset = [p for p in seq if drive[p.key]]
                    name = f"{policy}_{bp}_{lag}"
                    for start in [bounds[0]] if lag else starts(fresh, bridge):
                        eligible = [p for p in subset if p.end >= start]
                        budget = FloorBudget()
                        journal = Journal(tape, periods, bp)
                        cooldown = Pause() if policy in ("pause", "combined") else None
                        book = (
                            Execution(shots, mode, bp, lag, rules=book_rules)
                            if lag
                            else None
                        )
                        t, d, h, c = run(
                            eligible,
                            tape.meta,
                            caps,
                            guards,
                            pending,
                            ledger,
                            shock=True,
                            budget=budget,
                            journal=journal,
                            execution=book,
                            cooldown=cooldown,
                            preferred=grades if policy == "prefer" else None,
                        )
                        cash = validate(
                            t, d, h, budget, journal.entries, plans, tape.meta, "floor"
                        )
                        groups = check_pause(eligible, d, t, cooldown)
                        losses = max([v["streak"] for v in groups] + [0])
                        basic = concentration(t)
                        require(len(t) == c["fills"] and c["peak_slots"] <= 5)
                        if not lag:
                            rolling.append(
                                dict(
                                    policy=policy,
                                    fee=bp,
                                    start=iso(start),
                                    **basic,
                                    **cash,
                                    slots=c["peak_slots"],
                                    max_run=losses,
                                )
                            )
                        if start != bounds[0]:
                            continue
                        time, nav, peaks, risk = verify_positions(
                            t,
                            events[mode],
                            tape,
                            periods,
                            bp,
                            journal.entries,
                            bounds=bounds,
                        )
                        w = weekly(journal.entries, bounds)
                        same(w.sum(), basic["net"])
                        markets = {
                            m: concentration([r for r in t if r["market"] == m])
                            for m in ("crypto", "stock")
                        }
                        z = dict(
                            **basic,
                            **cash,
                            **risk,
                            **resample(w),
                            counts=c,
                            markets=markets,
                            max_run=losses,
                            signals=len(subset),
                            min_trade=min([x["net"] for x in t] + [0.0]),
                            trim=sum(bool(r["trim"]) for r in t),
                            days_since_exit=(
                                bounds[1]
                                - max([x["exit_end"] for x in t] + [bounds[0]])
                            )
                            / 86400,
                            years={
                                y: concentration(
                                    [x for x in t if iso(x["signal"])[:4] == y]
                                )
                                for y in (
                                    ("2023", "2024")
                                    if bridge
                                    else ("2022", "2023")
                                    if fresh
                                    else ("2024", "2025", "2026")
                                )
                            },
                            added=concentration(
                                [x for x in t if rows[x["key"]]["cohort"] == "added"]
                            ),
                        )
                        if policy == policies[0]:
                            before = t
                            weekly_base = w
                        else:
                            z.update(
                                effect=attribution(before, t),
                                difference=resample(w - weekly_base),
                            )
                        results[name] = z
                        for kind, arr in [
                            ("trades", [{f: r[f] for f in FIELDS} for r in t]),
                            ("cash", budget.values),
                            ("book", journal.entries),
                            ("limits", budget.rows),
                            ("orders", d),
                            ("slots", h),
                            ("peaks", peaks),
                            ("weeks", [dict(week=i, cash=x) for i, x in enumerate(w)]),
                            ("runs", groups),
                        ]:
                            export(out / (name + "_" + kind + ".csv"), arr)
                        if cooldown:
                            export(out / (name + "_skips.csv"), cooldown.skipped)
                        if book:
                            export(out / (name + "_quotes.csv"), book.log)
                        if bp == 14:
                            print(
                                name,
                                len(t),
                                round(z["net"], 4),
                                round(z["debit"], 3),
                                losses,
                                flush=True,
                            )
                        if not lag:
                            ticks = np.append(np.arange(*bounds, 86400), bounds[1])
                            prices = nav[time.searchsorted(ticks, side="right") - 1]
                            cashbook = [
                                dict(time=bounds[0], cash=500.0, floor=493.75)
                            ] + budget.values
                            pos = (
                                np.searchsorted(
                                    [r["time"] for r in cashbook], ticks, side="right"
                                )
                                - 1
                            )
                            export(
                                out / (name + "_daily.csv"),
                                [
                                    dict(
                                        date=iso(d),
                                        time=int(d),
                                        nav=float(v),
                                        cash=cashbook[j]["cash"],
                                        floor=cashbook[j]["floor"],
                                    )
                                    for d, v, j in zip(ticks, prices, pos, strict=True)
                                ],
                            )
    export(out / "starts.csv", rolling)
    (out / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=1))
    print("finished", len(results), len(rolling))


if __name__ == "__main__":
    import sys

    src, bank, out, *depth = map(Path, sys.argv[1:])
    simulate(src, bank, out, depth=depth[0] if depth else None)
