"""One rolling cash account with matched controls. No resets between data files."""

import json
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from admit_budget import AccountBudget
from archive import TZ, utc
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import resample, validate, verify_positions
from chain_inputs import END, PROTOCOL, START
from compare import export, loadcsv
from edge_study import flows
from payoff_study import prepare
from verify_minute import same
from window_account import run
from window_costs import check, concentration
from window_order import Pending

DAY = 86400
MAIN = "focus_staged_protect_book_14"
CONFIGS = (
    ("focus", "staged", "protect", "book"),
    ("focus", "staged", "protect", "close"),
    ("focus", "staged", "scale", "book"),
    ("focus", "staged", "fixed", "book"),
    ("focus", "reserve", "protect", "book"),
    ("pooled", "reserve", "protect", "book"),
)


class FloorBudget(AccountBudget):
    """Exploratory comparator. Keep the same floor but disable only the step multiplier."""

    def __init__(self):
        super().__init__("protect")

    def multiplier(self, fall):
        return 1.0


def iso(t):
    return datetime.fromtimestamp(int(t), TZ).date().isoformat()


def cohorts():
    return [START] + [
        utc(f"{y}-{m:02d}-01") // 1000
        for y in (2024, 2025, 2026)
        for m in range(1, 13)
        if (y, m) >= (2024, 8) and (y, m) <= (2026, 11)
    ]


def cost(entries, bp):
    return {
        k: dict(e, net_r=e["net_r"] - e["cost_r"] * (bp - 7) / 7)
        for k, e in entries.items()
    }


def load(src, bank):
    rows = loadcsv(src / "plans.csv")
    grades = {r["key"]: r for r in loadcsv(bank / "grades.csv")}
    pending = {
        r["key"]: Pending(
            r["reason"],
            int(r["release"]),
            float(r["cap"]),
            int(r["renewals"]),
            int(r["hit"]),
            int(r["adverse"]),
        )
        for r in loadcsv(bank / "pending.csv")
    }
    events = json.loads((bank / "events.json").read_text())
    periods = {r["key"]: r["period"] for r in rows}
    pools = {
        pool: prepare(
            [r for r in rows if grades[r["key"]]["ok_" + pool] == "1"], "floor"
        )
        for pool in ("focus", "pooled")
    }
    return periods, pending, events, pools


def weekly(records, last):
    # Consecutive 7-day intervals from the study start, keeping all idle weeks.
    stamps = np.arange(START, last + 1, DAY * 7)
    idx = [(r["time"] - START) // (7 * DAY) for r in records]
    return np.bincount(
        idx, weights=[r["change"] for r in records], minlength=len(stamps)
    ).astype(float)


def execute(src, bank, out):
    out.mkdir()
    periods, pending, events, pools = load(src, bank)
    results = {}
    rolling = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for pool, rule, policy, book in CONFIGS + (
            ("focus", "staged", "floor", "book"),
            ("focus", "staged", "protect", "skip"),
        ):
            seq, caps, guards = pools[pool]
            plans = {p.key: p for p in seq}
            entries = events[rule]
            for bp in PROTOCOL["one_side_bps"]:
                name = f"{pool}_{rule}_{policy}_{book}_{bp}"
                ledger = cost(entries, bp)
                rolling_test = (
                    pool == "focus"
                    and rule == "staged"
                    and policy in ("protect", "floor", "fixed")
                    and book == "book"
                )
                for start in cohorts() if rolling_test else [START]:
                    budget = (
                        FloorBudget() if policy == "floor" else AccountBudget(policy)
                    )
                    journal = Journal(tape, periods, bp) if book != "close" else None
                    selected = [
                        p
                        for p in seq
                        if p.end >= start
                        and (
                            book != "skip" or periods[p.key] not in PROTOCOL["bridges"]
                        )
                    ]
                    t, d, h, cnt = run(
                        selected,
                        tape.meta,
                        caps,
                        guards,
                        pending,
                        ledger,
                        shock=True,
                        budget=budget,
                        journal=journal,
                    )
                    records = (
                        journal.entries
                        if journal
                        else [
                            dict(
                                time=e["exit_end"],
                                key=e["key"],
                                kind="terminal",
                                change=e["net"],
                            )
                            for e in t
                        ]
                    )
                    if not journal:
                        check(list(map(flows, t)), d, h, tape.meta, bp)
                    integrity = validate(
                        t, d, h, budget, records, plans, tape.meta, policy
                    )
                    core = concentration(t)
                    last = max([END] + [e["exit_end"] for e in t])
                    idle = (last - max([start] + [e["exit_end"] for e in t])) / DAY
                    if rolling_test:
                        rolling.append(
                            dict(
                                start=iso(start),
                                fee=bp,
                                policy=policy,
                                **core,
                                **integrity,
                                idle=idle,
                                slots=cnt["peak_slots"],
                                orders=len(d),
                            )
                        )
                    if start != START:
                        continue
                    times, nav, back, risk = verify_positions(
                        t, entries, tape, periods, bp, records if journal else []
                    )
                    series = weekly(records, last)
                    same(series.sum(), core["net"])
                    r = dict(
                        **core,
                        **integrity,
                        **risk,
                        **resample(series),
                        idle=idle,
                        counts=cnt,
                        until=last,
                        floor=budget.floor(),
                        lock=sum(
                            r["per_slot"] == 0 and r["slots"] > 0 for r in budget.rows
                        ),
                        trims=sum(e["trim"] > 0 for e in t),
                        years={
                            k: concentration(
                                [e for e in t if iso(e["signal"])[:4] == k]
                            )
                            for k in ("2024", "2025", "2026")
                        },
                        markets={
                            k: concentration([e for e in t if e["market"] == k])
                            for k in ("crypto", "stock")
                        },
                        bridge=concentration(
                            [e for e in t if periods[e["key"]] in PROTOCOL["bridges"]]
                        ),
                        reasons=Counter(e["reason"] for e in t),
                    )
                    results[name] = r
                    cut = np.arange(START, last, DAY)
                    checkpoints = np.append(cut, last)
                    pos = times.searchsorted(checkpoints, side="right") - 1
                    state = [
                        dict(
                            time=START,
                            cash=500.0,
                            peak=500.0,
                            floor=493.75 if policy in ("protect", "floor") else None,
                        )
                    ] + budget.values
                    ix = (
                        np.searchsorted(
                            [a["time"] for a in state], checkpoints, side="right"
                        )
                        - 1
                    )
                    curve = [
                        dict(
                            time=int(ts),
                            date=iso(ts),
                            nav=nav[i],
                            cash=state[j]["cash"],
                            high=state[j]["peak"],
                            floor=state[j]["floor"],
                        )
                        for ts, i, j in zip(checkpoints, pos, ix, strict=True)
                    ]
                    for suffix, items in [
                        ("trades", t),
                        ("orders", d),
                        ("occupancy", h),
                        ("book", records),
                        ("cash", budget.values),
                        ("limits", budget.rows),
                        ("curve", curve),
                        ("peaks", back),
                        (
                            "weeks",
                            [dict(index=i, change=x) for i, x in enumerate(series)],
                        ),
                    ]:
                        export(out / (name + "_" + suffix + ".csv"), items)
                    print(
                        name,
                        len(t),
                        round(r["net"], 4),
                        round(r["dd_cash"], 4),
                        flush=True,
                    )
    export(out / "starts.csv", rolling)
    (out / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=1))
    return results


if __name__ == "__main__":
    import sys

    execute(*map(Path, sys.argv[1:]))
