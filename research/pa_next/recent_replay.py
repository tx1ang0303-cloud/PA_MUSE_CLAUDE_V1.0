"""Independent flat starts for the last three complete months and the last 91 days."""

import json
import sys
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np

from analog_queue import compare
from analog_study import run_one, stock
from attempt_verify import clocks
from balance_study import StudyTape
from chain_check import resample
from compare import export, loadcsv
from level_study import MODES, QUEUE, RULES, control, create, select
from level_verify import verify_setup
from path_study import evidence
from path_verify import accounts
from recent_inputs import END, JOIN, LEFT, SHIFT, date, rd
from session_queue import joint
from session_setup import WINDOWS
from session_verify import price_test
from verify_minute import require, same


def interval(values):
    if len(values) < 8:
        return {"lower": None, "upper": None, "positive": None, "weeks": len(values)}
    return resample(values)


PERIODS = {
    "calendar": (LEFT, JOIN),
    "rolling": (SHIFT, END),
    "sep": (LEFT, date("10-01")),
    "oct": (date("10-01"), date("11-01")),
    "nov": (date("11-01"), JOIN),
    "dec": (JOIN, END),
}


def pick(db, n, label):
    v = select(db, "all", label)
    start, end = PERIODS[n]
    v.seq = [
        p
        for p in v.seq
        if start <= p.end < end
        and (n != "calendar" or db.source[db.table[p.key]["parent"]] != "tail")
    ]
    keep = {p.key for p in v.seq}
    v.modes = {k: m for k, m in v.modes.items() if k in keep}
    v.entries = {k: r for k, r in v.entries.items() if k in keep}
    require(
        all(start <= e["entry_time"] < e["exit_end"] <= end for e in v.entries.values())
    )
    return v


def summary(folder, db, src):
    rows = []
    attribution = []
    for n, (start, end) in PERIODS.items():
        d = folder / n
        report = rd(d / "summary.json")
        for m in RULES:
            v = pick(db, n, m)
            for fee in (7, 14, 19):
                name = m + "_" + str(fee)
                trades = loadcsv(d / (name + "_trades.csv"))
                z = report[name]
                sums = Counter()
                for x in trades:
                    k = x["key"]
                    e = v.entries[k]
                    risk = float(x["risk"])
                    sale = risk * e["gross_r"]
                    expense = risk * e["cost_r"] * fee / 7
                    funding = risk * e["carry_r"]
                    same(sale - expense - funding, x["net"])
                    sums.update(
                        {
                            "gross": sale,
                            "fee": expense,
                            "funding": funding,
                            "risk": risk,
                        }
                    )
                    if fee == 14:
                        attribution.append(
                            dict(
                                period=n,
                                rule=m,
                                **x,
                                gross=sale,
                                charge=expense,
                                funding=funding,
                                level=db.table[k]["level"],
                                space=db.table[k]["space"],
                            )
                        )
                same(sums["gross"] - sums["fee"] - sums["funding"], z["net"])
                rows.append(
                    {
                        "period": n,
                        "rule": m,
                        "side_bps": fee,
                        "start": start,
                        "end": end,
                        "signals": len(v.seq),
                        "triggers": len(v.entries),
                        "n": z["n"],
                        "stock": z["markets"]["stock"]["n"],
                        "wins": z["wins"],
                        "losses": z["losses"],
                        "net": z["net"],
                        "pct": z["net"] / 5,
                        "gross": sums["gross"],
                        "charge": sums["fee"],
                        "funding": sums["funding"],
                        "risk": sums["risk"],
                        "best_removed": z["excluding_best"],
                        "drawdown": z["dd_cash"],
                        "worst": z["worst"],
                        "green_red": z["positive_to_loss"],
                        "partial": z["first"],
                        "partial_loss": z["first_loss"],
                        "slots": z["counts"]["peak_slots"],
                    }
                )
    export(folder / "cash_review.csv", rows)
    export(folder / "trades.csv", attribution)
    prev = loadcsv(src / "prior.csv")
    for v in rows:
        if v["period"] == "calendar":
            x = next(
                r
                for r in prev
                if r["rule"] == v["rule"] and int(r["fee"]) == v["side_bps"]
            )
            for field in ("n", "net", "wins", "losses"):
                same(x[field], v[field])
    print("Prior 30 calendar results matched", flush=True)


def main(src, out):
    out.mkdir()
    WINDOWS["late"] = (LEFT - 7200, END)
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = create(tape, src)
        db.source = rd(src / "origins.json")
        db.bounds = PERIODS
        db.starts = lambda n: [PERIODS[n][0]]
        ev = out / "evidence"
        evidence(tape, db, ev, modes=MODES)
        for k, v in [
            ("plans", list(db.table.values())),
            ("parents", db.log),
            ("patterns", db.history),
        ]:
            export(ev / (k + ".csv"), v)
        sample = loadcsv(ev / "sample.csv")
        rows = [x for x in rd(src / "depth.json") if x["row"] in sample]
        require(sample == [x["row"] for x in rows])
        (ev / "depth.json").write_text(json.dumps(rows, allow_nan=False))
        audit = out / "audit"
        audit.mkdir()
        with np.load(src / "frames.npz") as f:
            for r in loadcsv(src / "signals.csv"):
                s = r["symbol"]
                price_test(r, f["late_" + s], Decimal(tape.meta[s]["tickSz"]))
        verify_setup(src, tape, db)
        clocks(db, tape, out, audit, modes=MODES)
        for n in PERIODS:
            run_one(
                n,
                tape,
                db,
                out,
                rules=RULES,
                selector=pick,
                reference=control,
                estimate=interval,
            )
            compare(n, tape, db, out / (n + "_queue"), rules=QUEUE, selector=pick)
            stock(tape, db, ev, out, rules=RULES, selector=pick, modes=MODES, sample=n)
        summary(out, db, src)
        joint(
            ev,
            tape,
            db,
            audit,
            modes=MODES,
            rules=QUEUE,
            selector=pick,
            samples=tuple(PERIODS),
        )
        accounts(
            tape,
            db,
            out,
            audit,
            periods=tuple(PERIODS),
            books={n: "stock_" + n for n in PERIODS},
            queues=QUEUE,
            rules=RULES,
            baseline=control,
            select=pick,
            starts=db.starts,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
