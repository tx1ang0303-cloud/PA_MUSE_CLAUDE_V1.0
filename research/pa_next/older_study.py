"""Replay history, transfer and controls separately. Synthetic sizing is a stress test only."""

import sys
from collections import defaultdict
from decimal import Decimal
from itertools import pairwise
from math import fsum
from pathlib import Path

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import compare
from chain_study import iso
from compare import export, loadcsv
from older_archive import BOUND, RIGHT, START
from older_fit import CLEAN, halves
from opening_paths import read
from quota_check import check_state, stress
from quota_stream import manifest
from quota_study import inputs, trial
from recent_inputs import END, SHIFT
from room_transfer import ORIGINS
from runner_ledger import Valuation
from runner_paths import load
from verify_minute import require, same


def limits(case, pool):
    if case in ("history", "actual"):
        left = START if case == "history" else CLEAN
        return [t for t in BOUND if left <= t <= RIGHT]
    if pool == "recent":
        return [SHIFT, END]
    return [*ORIGINS, END]


def resize(x, multiple):
    if type(multiple) is not int or multiple <= 0:
        raise ValueError("integer size multiplier required")
    return float(Decimal(str(x)) * multiple)


def next_pair(qty, step, stress):
    """Smallest legal increase to an existing two-way sale, at constant unit risk."""
    q, j, v = (Decimal(str(x)) for x in (qty, step, stress))
    if not all(x.is_finite() and x > 0 for x in (q, j, v)) or q % (2 * j):
        raise ValueError("invalid pair")
    return float(q + 2 * j), float((q + 2 * j) * v / q)


def scale(db, book, r, tag):
    for factor in (1, 2, 5, 10):
        quotes = []
        risks = []
        notionals = []
        for k, x in sorted(r.tx.items()):
            p = db.plans[k]
            spec = book.tape.meta[p.symbol]
            qty = resize(x["qty"], factor)
            y = book.quote("halves", k, qty, tag["fee"], tag["extra"])
            same(y.net, factor * x["net"])
            require(y.info["exit_end"] == x["exit_end"])
            quotes.append(y)
            risks.append(stress(p, spec, qty))
            notionals.append(y.info["entry"] * qty * float(spec["ctVal"]))
        net = fsum(y.net for y in quotes)
        give = fsum(y.info["giveback"] for y in quotes)
        loss = fsum(min(0, y.net) for y in quotes)
        _a, i = np.unique(
            np.concatenate([np.array([r.t[0]]), *(y.times for y in quotes)]),
            return_inverse=True,
        )
        nav = np.bincount(
            i.ravel(), weights=np.concatenate([np.zeros(1), *(y.delta for y in quotes)])
        ).cumsum()
        dd = float(np.max(np.maximum.accumulate(nav) - nav))
        for f, v in (("net", net), ("giveback", give), ("debit", loss), ("dd", dd)):
            same(v, factor * r.v[f])
        same(nav[-1], net)
        yield dict(
            **tag,
            multiple=factor,
            n=len(quotes),
            net=net,
            percent=net / 5,
            dd=dd,
            giveback=give,
            debit=loss,
            worst=min([0.0] + [y.net for y in quotes]),
            stress=max([0.0] + risks),
            over=sum(z > 1.25 + 1e-8 for z in risks),
            notional=max([0.0] + notionals),
        )


def segments(r, tag, bounds):
    require(
        bounds[0] == r.t[0] and all(x["exit_end"] <= bounds[-1] for x in r.tx.values())
    )
    for a, b in pairwise(bounds):
        l, r0 = r.t.searchsorted([a, b], side="right")
        nav = r.nav[l - 1 : r0]
        closed = [x for x in r.tx.values() if a < x["exit_end"] <= b]
        yield dict(
            **tag,
            start=iso(a),
            end=iso(b),
            n=len(closed),
            net=float(nav[-1] - nav[0]),
            dd=float(np.max(np.maximum.accumulate(nav) - nav)),
            giveback=fsum(x["giveback"] for x in closed),
            debit=fsum(min(0, x["net"]) for x in closed),
        )


def replay(tables, db, book, flags, cases, pools):
    for pool in pools:
        control = {}
        for case in cases:
            part = [r for r in flags if r["case"] == case]
            bounds = limits(case, pool)
            start = bounds[0]
            seq, keep = inputs(db, part, "ny", pool, start)
            options = ("bounded",)
            for arm, runs, state in trial(db, book, seq, keep, start, arms=options):
                if state is not None:
                    check_state(db, book, state)
                if arm == "legacy":
                    baseline = runs
                if case == "original":
                    control[arm] = runs
                for c, r in runs.items():
                    fee, extra = c
                    tag = {
                        "case": case,
                        "pool": pool,
                        "arm": arm,
                        "fee": fee,
                        "extra": extra,
                    }
                    ref = (
                        control[arm][c] if case in ("extend", "exact") else baseline[c]
                    )
                    delta = compare(ref, r, tag, tables["change"])
                    months = list(segments(r, tag, bounds))
                    same(fsum(y["net"] for y in months), r.v["net"])
                    same(sum(y["n"] for y in months), r.v["n"])
                    tables["periods"].extend(months)
                    tables["accounts"].append(
                        dict(
                            **tag,
                            start=iso(start),
                            end=iso(bounds[-1]),
                            legacy_count=len(seq),
                            kept=len(keep),
                            **r.v,
                            **delta,
                        )
                    )
                    tables["sizes"].extend(scale(db, book, r, tag))
                    for k, x in sorted(r.tx.items()):
                        p = db.plans[k]
                        e = book.bank["halves"][k]
                        qty = x["qty"]
                        risk = stress(p, book.tape.meta[p.symbol], qty)
                        next_qty, next_stress = next_pair(
                            qty, book.tape.meta[p.symbol]["lotSz"], risk
                        )
                        require(p.side * (x["stop"] - p.stop) >= 0)
                        tables["trades"].append(
                            dict(
                                **tag,
                                key=k,
                                symbol=p.symbol,
                                market=p.market,
                                side=p.side,
                                entry_time=x["entry_time"],
                                exit_end=x["exit_end"],
                                entry=x["entry"],
                                original=p.stop,
                                stop=x["stop"],
                                qty=qty,
                                stress=risk,
                                next_qty=next_qty,
                                next_stress=next_stress,
                                net=x["net"],
                                peak=x["peak"],
                                back=x["giveback"],
                                trim=x["trim"],
                                trim_px=e["trim_px"] if x["trim"] else 0,
                                first=x["first"],
                                first_px=e["half"] if x["first"] else 0,
                                second=x["second"],
                                final=x["final_px"],
                                reason=x["reason"],
                            )
                        )
                print(
                    case,
                    pool,
                    arm,
                    runs[14, 0].v["n"],
                    round(runs[14, 0].v["net"], 5),
                    flush=True,
                )


def run(src, path, root, bank, fit, dest, expected=None):
    manifest()
    flags = loadcsv(fit / "calls.csv")
    tables = defaultdict(list)
    db = read(path)
    with StudyTape(src) as tape:
        replay(
            tables,
            db,
            Valuation(tape, {"halves": halves(db, tape)}),
            flags,
            ("history", "actual"),
            ("primary", "reserve"),
        )
    db = read(root / "ny")
    with StudyTape(root) as tape:
        replay(
            tables,
            db,
            Valuation(tape, load(bank)),
            flags,
            ("original", "extend", "exact"),
            ("primary", "recent", "reserve"),
        )
    dest.mkdir()
    for k, v in tables.items():
        export(dest / (k + ".csv"), v)
    if expected:
        require(inventory(expected) == inventory(dest))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
