"""Post-hoc diagnostic only. Replay the same plans with a different nominal cap.
Compare anchor dependence without refilling slots or compounding after deletion.
"""

import json
import sys
from math import fsum
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import validate
from chain_study import FloorBudget, cost, iso
from compare import export, loadcsv
from opening_paths import read
from pair_review import idx, pick
from paper_size import PaperSize
from probe_signal import protocol
from recent_inputs import SHIFT
from room_mixed import combine
from room_transfer import ORIGINS
from verify_minute import require, same
from window_account import run


def gross(fills, meta):
    values = []
    deltas = {}

    def add(t, x):
        deltas.setdefault(t, []).append(x)

    for r in fills:
        q = float(r["qty"]) * float(meta[r["symbol"]]["ctVal"])
        x = q * float(r["entry"])
        require(x > 0)
        values.append(x)
        add(r["entry_time"], x)
        halfway = r["first"] or r["trim"]
        if halfway:
            add(halfway + 60, -x / 2)
        add(r["exit_end"], -x / 2 if halfway else -x)
    level = high = 0
    for t in sorted(deltas):
        level += fsum(deltas[t])
        high = max(high, level)
        require(level >= -1e-8)
    same(level, 0)
    return {
        "single": max(values, default=0),
        "typical": median(values or [0]),
        "concurrent": high,
        "vs_initial": high / 500,
    }


def replay(db, tape, seq, entries, start, size):
    require(size in (PaperSize.CURRENT, PaperSize.AMOUNT))
    budget = FloorBudget()
    budget.paper_size = size
    journal = Journal(tape, db.series, 14)
    tx, bids, history, counts = run(
        [p for p in seq if p.end >= start],
        tape.meta,
        db.caps,
        db.guards,
        db.pending,
        cost(entries, 14),
        shock=True,
        budget=budget,
        journal=journal,
    )
    stats = validate(
        tx, bids, history, budget, journal.entries, db.plans, tape.meta, "floor"
    )
    require(
        counts["peak_slots"] <= 5
        and stats["max_single"] <= 0.002500001
        and stats["max_total"] <= 0.012500001
        and not counts.get("pending_across_batches", 0)
    )
    return tx, bids, stats


def details(db, tape, bank, signals, folder, arm, gate, kind):
    recent = kind == "recent"
    starts = [SHIFT] if recent else ORIGINS
    target = folder / "selected" / (kind + "_14")
    selector = {"variant": arm, "ledger": "solo", "gate": gate}
    ref = idx(pick(loadcsv(target / "starts.csv"), **selector), "start")
    seq = [
        p
        for k, p in db.plans.items()
        if p.end >= starts[0]
        and int(signals[k]["rank"]) <= 12
        and int(signals[k]["positive"])
        and (gate == "all" or int(signals[k][gate]))
    ]
    entries = {p.key: bank[arm][p.key] for p in seq if p.key in bank[arm]}
    for start in starts:
        r = ref[iso(start)]
        for size in (PaperSize.CURRENT, PaperSize.AMOUNT):
            tx, bids, stats = replay(db, tape, seq, entries, start, size)
            txmap = {x["key"]: x["qty"] for x in tx}
            bidmap = {x["key"]: x["qty"] for x in bids}
            require(len(tx) == len(txmap) and len(bids) == len(bidmap))
            net = {x["key"]: x["net"] for x in tx}
            pnl = fsum(net.values())
            best = max(net, key=net.get, default="")
            if size == PaperSize.CURRENT:
                orig, orders = txmap, bidmap
                if start == starts[0]:
                    anchor = best
                    require(anchor and net[anchor] > 0)
                same(len(tx), r["n"])
                same(len(bids), r["orders"])
                same(pnl, r["net"])
                for k in ("max_single", "max_total", "cash_high", "cash_dd"):
                    same(r[k], stats[k])
            yield dict(
                sample=kind,
                variant=arm,
                gate=gate,
                start=iso(start),
                nominal=size.nominal,
                n=len(tx),
                orders=len(bids),
                changed_orders=int(orders != bidmap),
                changed_fills=int(orig != txmap),
                net=pnl,
                best=best,
                less_best=pnl - net.get(best, 0),
                anchor=anchor,
                contains_anchor=int(anchor in net),
                less_anchor=pnl - net.get(anchor, 0),
                **gross(tx, tape.meta),
            )


def analyze(pa48, paths, replay_folder, dest, expected=None):
    protocol()
    dest.mkdir()
    db = read(pa48 / "combined")
    bank = json.loads((paths / "combined" / "paths51.json").read_text())
    folder = replay_folder / "combined"
    signals = idx(loadcsv(folder / "signals52.csv"), "key")
    with TemporaryDirectory() as tmp:
        combine(pa48 / "source", pa48 / "transfer", Path(tmp))
        with StudyTape(Path(tmp)) as tape:
            rows = [
                r
                for kind in ("primary", "recent")
                for arm in ("union", "pair_floor")
                for gate in ("all", "both")
                for r in details(db, tape, bank, signals, folder, arm, gate, kind)
            ]
    export(dest / "starts.csv", rows)
    print(
        len(rows),
        "comparisons and controls",
        sum(x["changed_fills"] for x in rows),
        "changed",
    )
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
