"""Measure dependence on earlier shadow ledgers. Never used for execution."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from analog_study import account
from attempt_run import inventory
from balance_study import StudyTape
from chain_check import verify_positions
from chain_study import iso
from compare import export, loadcsv
from context_checks import realized
from context_review import active, normal
from context_study import protocol
from opening_paths import read
from opening_study import POOLS, Accounts, horizons
from protect_review import ledger, select
from protect_study import group
from recent_inputs import END, SHIFT
from recent_replay import interval
from room_review import keyed
from slice_study import inputs
from verify_minute import require, same

ARMS = ("union", "sync", "context", "clean")


def differences(prior, modern, orders, requests):
    original = {x["key"]: x for x in prior}
    lots = {x["key"]: x["qty"] for x in orders}
    updated = {x["key"]: x["qty"] for x in requests}
    actual = {x["key"]: x for x in modern}
    require(
        len(prior) == len(original)
        and len(modern) == len(actual)
        and len(lots) == len(orders)
        and len(updated) == len(requests)
    )
    overlap = original.keys() & actual.keys()
    for k in overlap:
        same(
            actual[k]["net"] / actual[k]["qty"], original[k]["net"] / original[k]["qty"]
        )
        require(actual[k]["entry_time"] == original[k]["entry_time"])
    extra = actual.keys() - original.keys()
    dropped = original.keys() - actual.keys()
    return {
        "new_reservations": len(updated.keys() - lots.keys()),
        "higher_orders": sum(
            updated[k] > lots[k] for k in updated.keys() & lots.keys()
        ),
        "extra": len(extra),
        "lost": len(dropped),
        "larger": sum(actual[k]["qty"] > original[k]["qty"] for k in overlap),
        "worse": sum(
            x["net"] < min(0.0, original[k]["net"] if k in original else 0.0) - 1e-8
            for k, x in actual.items()
        ),
        "extra_net": fsum(actual[k]["net"] for k in sorted(extra)),
        "lost_net": fsum(-original[k]["net"] for k in sorted(dropped)),
        "resize": fsum(actual[k]["net"] - original[k]["net"] for k in sorted(overlap)),
    }


def window(t, nav, tx):
    if t[0] > SHIFT:
        return None, None
    at = nav[t <= SHIFT][-1]
    later = [x for x in tx if x["entry_time"] >= SHIFT]
    delta = float(nav[-1] - at)
    if not any(x["entry_time"] < SHIFT < x["exit_end"] for x in tx):
        same(delta, fsum(x["net"] for x in later))
    return len(later), delta


class Compare:
    def __init__(self, tag, book, reference, first):
        self.tag = tag
        self.old = Accounts(tag, book, -1)
        self.reference = reference
        self.first = first
        self.rows = []
        self.windows = []
        self.details = []

    def __call__(self, db, tape, v, bp, start):
        # Standalone input is the panel itself. Obtain control results separately.
        stand = account(db, tape, v, bp, start)
        tx, requests, _, counts, money, cash = stand
        ctrl, orders, _, _, _, journal = self.old(db, tape, v, bp, start)
        summary = self.reference[iso(start)]
        base_net = fsum(x["net"] for x in ctrl)
        same(summary["net"], base_net)
        same(summary["n"], len(ctrl))
        clock, nav, peaks, draw = verify_positions(
            tx, v.entries, tape, db.series, bp, cash, bounds=(start, END)
        )
        prev, curve, _, old = verify_positions(
            ctrl, v.entries, tape, db.series, bp, journal, bounds=(start, END)
        )
        old_n, old_net = window(prev, curve, ctrl)
        current_n, current_net = window(clock, nav, tx)
        delta = differences(ctrl, tx, orders, requests)
        net = fsum(x["net"] for x in tx)
        same(net, base_net + delta["extra_net"] + delta["lost_net"] + delta["resize"])
        stressed = fsum(realized(x, bp) * x["risk"] for x in tx)
        row = dict(
            **self.tag,
            start=iso(start),
            ctrl_n=len(ctrl),
            ctrl_net=base_net,
            n=len(tx),
            net=net,
            stress=stressed,
            dd=draw["dd_cash"],
            ctrl_dd=old["dd_cash"],
            flips=draw["positive_to_loss"],
            giveback=fsum(max(0, x["peak"] - max(0, x["net"])) for x in peaks),
            first_loss=sum(bool(x["first"]) and x["net"] < 0 for x in tx),
            late_n=current_n,
            late_net=current_net,
            late_control_n=old_n,
            late_control_net=old_net,
            turnover=fsum(
                x["qty"] * float(tape.meta[x["symbol"]]["ctVal"]) * x["entry"]
                for x in tx
            ),
            slots=counts["peak_slots"],
            **money,
            **delta,
        )
        self.rows.append(row)
        if bp == 14 and self.tag["sample"] != "recent":
            self.windows.extend(horizons(self.tag, start, db, tx, v, tape))
        if start == self.first:
            for x in tx:
                self.details.append(
                    dict(
                        **self.tag,
                        key=x["key"],
                        symbol=x["symbol"],
                        entry_time=x["entry_time"],
                        qty=x["qty"],
                        entry=x["entry"],
                        first=x["first"],
                        trim=x["trim"],
                        net=x["net"],
                    )
                )
        return stand


def evaluate(records, full, periods):
    tests = []
    for name in ARMS:
        starts = [x for x in records if x["variant"] == name]
        selected = [x for x in full if x["variant"] == name]
        (r,) = [x for x in selected if x["fee"] == 14]
        checks = {
            "positive": all(x["net"] > 0 for x in starts),
            "fees": all(x["net"] > 0 for x in selected),
            "first": all(not x["first_loss"] for x in starts),
            "limits": all(
                x["slots"] <= 5
                and x["max_single"] <= 0.00250001
                and x["max_total"] <= 0.01250001
                and not x["breaches"]
                for x in starts
            ),
            "no_growth": all(
                not any(
                    x[f]
                    for f in (
                        "new_reservations",
                        "higher_orders",
                        "extra",
                        "larger",
                        "worse",
                    )
                )
                for x in starts
            ),
            "no_drawdown_increase": all(x["dd"] <= x["ctrl_dd"] + 1e-8 for x in starts),
            "no_giveback": all(
                x["back"] <= 1e-8 and not x["flips"] and x["giveback"] <= 1e-8
                for x in starts
            ),
            "stress": all(x["stress"] > 0 for x in starts),
            "lower": r["lower"] > 0 and r["paired_lower"] > 0,
            "markets": min(r["crypto_less_best"], r["stock_less_best"]) > 0,
            "periods": all(x["net"] > 0 for x in periods if x["variant"] == name),
            "improves": r["net"] > r["baseline"],
            "loss": r["debit"] >= r["prior_debit"] - 1e-8
            and r["worst"] >= r["prior_worst"] - 1e-8,
            "streak": r["streak"] <= r["prior_streak"],
            "relative_dd": r["dd"] <= r["prior_dd"] + 1e-10,
        }
        tests.append(
            {
                "variant": name,
                "passed": all(checks.values()),
                "failed": " ".join(k for k, b in checks.items() if not b),
            }
        )
    return tests


def sample(src, pa48, pa49, trial, dest, origins, pool):
    dest.mkdir()
    db = read(pa48)
    bank = json.loads((pa49 / "exits.json").read_text())
    rows = keyed(loadcsv(trial / "decisions.csv"))
    stamps = [SHIFT] if pool == "recent" else origins
    allrows, full, periods, details = [], [], [], []
    with StudyTape(src) as tape:
        for fee in (14, 7, 19):
            path = trial / "positive_free" / f"{pool}_{fee}"
            states = loadcsv(path / "starts.csv")
            reference = loadcsv(path / "accounts.csv")
            book = {}
            for name in ARMS:
                tag = {"variant": name, "sample": pool, "fee": fee}
                seq = [
                    p
                    for k, p in db.plans.items()
                    if p.end >= stamps[0]
                    and (int(rows[k]["rank"]) > 12) == (pool == "reserve")
                    and int(rows[k]["positive"])
                    and active(rows[k], name)
                ]
                entries = {
                    p.key: bank["union" if normal(rows[p.key], name) else "slice_sync"][
                        p.key
                    ]
                    for p in seq
                    if p.key in bank["union"]
                }
                v = SimpleNamespace(
                    seq=seq, pending=db.pending, rank=None, entries=entries
                )
                ctrl = {x["start"]: x for x in select(states, variant=name)}
                runner = Compare(tag, book, ctrl, stamps[0])
                total, w, trade, _, _, _ = group(
                    tape,
                    db,
                    v,
                    fee,
                    (stamps[0], END),
                    stamps,
                    "base",
                    {},
                    run_account=runner,
                )
                for x in trade:
                    ledger(dict(x, trial="runner_cap", fee=fee), tape, db)
                (prior,) = select(reference, variant=name)
                old = np.array(
                    [
                        float(z["net"])
                        for z in select(loadcsv(path / "weeks.csv"), variant=name)
                    ]
                )
                same(old.sum(), prior["net"])
                full.append(
                    dict(
                        **tag,
                        **total,
                        baseline=float(prior["net"]),
                        paired_lower=interval(w - old)["lower"],
                        prior_dd=float(prior["dd"]),
                        prior_debit=float(prior["debit"]),
                        prior_worst=float(prior["worst"]),
                        prior_streak=int(prior["streak"]),
                    )
                )
                allrows.extend(runner.rows)
                periods.extend(runner.windows)
                details.extend(runner.details)
    for title, data in (
        ("starts", allrows),
        ("accounts", full),
        ("periods", periods),
        ("trades", details),
        ("gates", evaluate(allrows, full, periods)),
    ):
        if data:
            export(dest / (title + ".csv"), data)
    print(dest, "checked", flush=True)


def study(pa48, pa49, trial, dest, expected=None):
    protocol()
    rule = Path(__file__).with_name("context50_single.json")
    require(
        sha256(rule.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "5cfe70ed6fa0c607a72e49500a1a4371a89f4f36243e2589cf9b801cae6cfff8"
    )
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ProcessPoolExecutor(max_workers=5) as pool,
    ):
        jobs = []
        for panel, src, root, result, origins in inputs(pa48, trial, Path(temp)):
            (dest / panel).mkdir()
            jobs.extend(
                pool.submit(
                    sample,
                    src,
                    root,
                    pa49 / panel,
                    result,
                    dest / panel / n,
                    origins,
                    n,
                )
                for n in reversed(POOLS)
            )
        for job in jobs:
            job.result()
    if expected:
        require(inventory(expected) == inventory(dest))
        print("Standalone comparable")


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        raise SystemExit("context_single.py PA48 PA49 STUDY NEW_DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:]))
