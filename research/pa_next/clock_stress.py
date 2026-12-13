"""Reallocate following a debit at the actual protective exit. Do not change triggers."""

import json
import sys
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np

from analog_study import cost
from analog_study import run as allocate
from attempt_run import inventory
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import validate, verify_positions
from chain_study import iso
from clock_profit import POLICIES, Settled, account, independent, verify_plan
from clock_study import POOLS, choose, features, joint
from compare import export, loadcsv
from context_checks import realized
from pair_review import idx, pick
from probe_study import COSTS, windows
from protect_study import cap_request
from recent_inputs import END
from room_transfer import ORIGINS
from step_study import origin
from verify_minute import require, same
from window_verify import amounts


def charge(e, qty):
    if e["reason"] in ("gap_target", "target", "time"):
        return 0.0
    if e["reason"] not in ("stop", "gap_stop", "crossed_guard") or e.get("slice_time"):
        raise ValueError("unrecognized exit")
    return e["final_px"] * qty * (0.00025 if e["first"] or e["trim"] else 0.0005)


class Paid(Journal):
    def register(self, trade):
        fee = charge(
            trade, trade["qty"] * float(self.tape.meta[trade["symbol"]]["ctVal"])
        )
        super().register(dict(trade, net=trade["net"] + fee))
        if fee:
            t = trade["exit_end"]
            self.pending[t].append(
                {"key": trade["key"], "time": t, "kind": "stop_debit", "change": -fee}
            )


def replay(db, tape, entries, ledger, fee, start, mode, seq, reference):
    budget = Settled(mode)
    journal = Paid(tape, db.series, fee)
    caps = (
        db.caps
        if reference is None
        else {p.key: cap_request(p, db.caps[p.key], reference.get(p.key)) for p in seq}
    )
    trades, bids, history, counts = allocate(
        seq,
        tape.meta,
        caps,
        db.guards,
        db.pending,
        ledger,
        shock=True,
        budget=budget,
        journal=journal,
    )
    report = validate(
        trades, bids, history, budget, journal.entries, db.plans, tape.meta, "floor"
    )
    require(
        counts["peak_slots"] <= 5
        and report["max_single"] <= 0.002500001
        and report["max_total"] <= 0.012500001
        and not counts.get("pending_across_batches", 0)
    )
    requests = {}
    risk = defaultdict(float)
    for b in bids:
        k = b["key"]
        t = b["signal"]
        if reference is not None:
            when, amount, qty = reference[k]
            require(t == when and b["margin"] <= amount and b["qty"] <= qty)
        requests[k] = (t, b["margin"], b["qty"])
        p = db.plans[k]
        risk[t] += amounts(b, p, tape.meta[p.symbol])[-1]
    for row in budget.rows:
        require(
            risk[row["time"]]
            <= max(0.0, row["cash"] - independent(row["peak"], mode) - row["risk"])
            + 1e-8
        )
    plain = []
    actual = idx(trades, "key")
    paid = {}
    for e in trades:
        k = e["key"]
        unchanged = realized(entries[k], fee, False) * e["risk"]
        same(e["net"], realized(entries[k], fee, True) * e["risk"])
        plain.append(dict(e, net=unchanged))
        paid[k] = unchanged - e["net"]
    rows = []
    total = 0.0
    for v in journal.entries:
        if v["kind"] == "stop_debit":
            k = v["key"]
            same(paid.pop(k), -v["change"])
            require(v["time"] == actual[k]["exit_end"])
            total -= v["change"]
        else:
            rows.append(v)
    require(all(abs(x) < 1e-9 for x in paid.values()))
    t, nav, _, _ = verify_positions(
        plain, entries, tape, db.series, fee, rows, bounds=(start, END)
    )
    for x in journal.entries:
        if x["kind"] == "stop_debit":
            nav[t >= x["time"]] += x["change"]
    value = fsum(x["net"] for x in trades)
    same(nav[-1], 500 + value)
    return (
        requests,
        actual,
        {
            "n": len(trades),
            "orders": len(bids),
            "net": value,
            "dd_cash": float(max(np.maximum.accumulate(nav) - nav)),
            "stop_fees": total,
            "cash_high": report["cash_high"],
            "cash_back": report["back"],
            "breaches": sum(
                b["cash"] + 1e-8 < independent(b["peak"], mode) for b in budget.values
            ),
            "worst": min([0.0] + [x["net"] for x in trades]),
        },
    )


def remove(db, tape, entries, seq, start, tag, out):
    for discarded in seq:
        reduced = [p for p in seq if p.key != discarded.key]
        cap = None
        for mode in POLICIES:
            v, tx, bids, _, _ = account(
                db, tape, reduced, entries, 14, start, mode, cap
            )
            require(discarded.key not in tx and discarded.key not in bids)
            if mode == "original":
                cap = bids
                old = tx
            require(
                tx.keys() <= old.keys()
                and all(r["net"] >= min(old[k]["net"], 0) - 1e-8 for k, r in tx.items())
            )
            out.append(dict(**tag, policy=mode, removed=discarded.key, **v))


def run(root, folder, trial, budget, dest, expected=None):
    verify_plan()
    dest.mkdir()
    db = joint(root, folder)
    opts = features(root, folder)
    entries = json.loads((trial / "exits.json").read_text())
    saved = loadcsv(budget / "restarts.csv")
    tables = defaultdict(list)
    with StudyTape(root) as tape:
        for fee in COSTS:
            ledger = cost(entries, fee)
            for k, e in ledger.items():
                e["net_r"] = realized(entries[k], fee, True)
            for pool in POOLS:
                starts, _ = origin("both", pool, ORIGINS)
                keys = choose(opts, pool)
                for arm in ("ny", "shared", "adapted"):
                    tag = {"variant": arm, "fee": fee, "sample": pool}
                    controls = pick(saved, **tag)
                    for i, start in enumerate(starts):
                        seq = [
                            p
                            for k, p in db.plans.items()
                            if k in keys[arm] and p.end >= start
                        ]
                        cap = regular = None
                        if i == 0 and pool != "recent" and fee == 14:
                            remove(
                                db,
                                tape,
                                entries,
                                seq,
                                start,
                                tag,
                                tables["leave_one_out"],
                            )
                        for mode in POLICIES:
                            hdr = dict(**tag, policy=mode)
                            (x,) = pick(controls, policy=mode, start=iso(start))
                            bids, tx, r = replay(
                                db, tape, entries, ledger, fee, start, mode, seq, cap
                            )
                            if mode == "original":
                                cap = bids
                                ref = tx
                            require(tx.keys() <= ref.keys())
                            for k, y in tx.items():
                                require(
                                    y["net"] >= min(0.0, ref[k]["net"]) - 1e-8
                                    and y["qty"] <= ref[k]["qty"]
                                )
                            tables["paid"].append(
                                dict(
                                    **hdr,
                                    start=iso(start),
                                    static=x["stress"],
                                    diff=r["net"] - float(x["stress"]),
                                    **r,
                                )
                            )
                            if pool != "recent" and fee == 14:
                                v, trades, base, t, nav = account(
                                    db,
                                    tape,
                                    seq,
                                    entries,
                                    fee,
                                    start,
                                    mode,
                                    regular,
                                )
                                if mode == "original":
                                    regular = base
                                same(v["net"], x["net"])
                                tables["windows"].extend(
                                    windows(
                                        t, nav, list(trades.values()), hdr, ORIGINS, i
                                    )
                                )
    for name, rows in sorted(tables.items()):
        export(dest / (name + ".csv"), rows)
        print(name, len(rows), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
