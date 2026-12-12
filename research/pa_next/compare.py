"""Compare joint position limits before simulated fills. Consume the replay output folder."""

import argparse
import csv
import json
from dataclasses import replace
from itertools import groupby, pairwise
from pathlib import Path
from statistics import fmean

from allocation import Confirmation, PaperQueue, Plan, Request, Snapshot, quality


def allocate(now, orders, active, limit, policy, eligible):
    # Synthetic paper orders, one equal risk and collateral unit per candidate.
    book = Snapshot(
        "study", 1, now, limit, limit, tuple(active), True, False, True, limit
    )
    q = PaperQueue(book)
    changes = []
    if policy == "batch":
        q.batch([Request(p, 1, 1, eligible(p), now, True) for p in orders])
        assert len(q.snapshot.slots) <= limit
        return [s for s in q.snapshot.slots if s.state == "reserved"], changes
    for p in sorted(orders, key=lambda p: p.symbol):
        x = Request(p, 1, 1, eligible(p), now, True)
        d = q.submit(x, swap=policy == "replace")
        if d.action == "await_cancel":
            old = q.waiting[0]
            snap = q.snapshot
            reduced = replace(
                snap,
                seq=snap.seq + 1,
                slots=tuple(a for a in snap.slots if a.key != old.key),
            )
            ack = Confirmation(
                snap.account, old.key, old.exchange_id, "cancelled", 0, True
            )
            d = q.confirm(ack, reduced, x)
            assert d.action == "paper_reserve"
            changes.append(
                {
                    "signal": now,
                    "weak": old.symbol,
                    "weak_grade": quality(old.request.plan),
                    "strong": p.symbol,
                    "strong_grade": quality(p),
                    "limit": limit,
                }
            )
        if d.action == "paper_reserve":
            snapshot = q.snapshot
            row = replace(
                snapshot.slots[-1], state="working", exchange_id="sim/" + p.key
            )
            q.snapshot = replace(snapshot, slots=snapshot.slots[:-1] + (row,))
    assert len(q.snapshot.slots) <= limit
    return [s for s in q.snapshot.slots if s.state == "working"], changes


def trial(plans, events, limit, policy, eligible):
    active = {}
    held = peak = 0
    wins = []
    changes = []
    decisions = []
    for now, orders in groupby(plans, key=lambda p: p.end):
        active = {key: v for key, v in active.items() if v[0] > now}
        selected, swaps = allocate(
            now, list(orders), [v[1] for v in active.values()], limit, policy, eligible
        )
        changes.extend(swaps)
        peak = max(peak, len(active) + len(selected))
        held += len(selected)
        # Outcome lookup starts only AFTER all decisions for this timestamp.
        for row in selected:
            e = events.get((now, row.symbol))
            decisions.append(
                {
                    "signal": now,
                    "symbol": row.symbol,
                    "plan": row.key,
                    "grade": quality(row.request.plan),
                    "filled": int(e is not None),
                }
            )
            if e:
                wins.append(e)
                active[row.key] = (
                    int(e["exit_end"]),
                    replace(row, state="position", filled=1),
                )
        assert len(active) <= limit
    metrics = {
        "limit": limit,
        "policy": policy,
        "selected": held,
        "swaps": len(changes),
        "peak": peak,
        "filled": len(wins),
        "expired": held - len(wins),
        "crypto": sum(e["market"] == "crypto" for e in wins),
        "stock": sum(e["market"] == "stock" for e in wins),
        "positive": sum(float(e["net_r"]) > 0 for e in wins),
        "avg_net_r": fmean(float(e["net_r"]) for e in wins) if wins else None,
        "avg_stress_r": fmean(float(e["stress_r"]) for e in wins) if wins else None,
    }
    return metrics, decisions, changes


def export(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def loadcsv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run(folder, config, destination):
    plans = [
        Plan(**v)
        for v in json.loads((folder / "plans.json").read_text(encoding="utf8"))
    ]
    if len({p.key for p in plans}) != len(plans) or any(
        a.end > b.end for a, b in pairwise(plans)
    ):
        raise ValueError("invalid chronology")
    events = {
        (int(e["signal"]), e["symbol"]): e for e in loadcsv(folder / "events.csv")
    }
    destination.mkdir(exist_ok=False, parents=True)
    metrics = []
    for limit in (1, 3, 5):
        for policy in ("fifo", "replace", "batch"):
            m, d, c = trial(plans, events, limit, policy, lambda p: True)
            metrics.append(m)
            if limit == 5:
                export(destination / (policy + ".csv"), d)
                if policy == "replace":
                    export(destination / "changes.csv", c)
    passed = {
        (r["market"], r["setup"])
        for r in loadcsv(folder / "screen.csv")
        if r["pass_research"] == "True"
    }
    split = (config["begin"] + config["end"]) // 2
    m, _, _ = trial(
        [p for p in plans if p.end >= split],
        events,
        5,
        "batch",
        lambda p: (p.market, p.setup) in passed,
    )
    metrics.append(dict(m, policy="screened_later"))
    export(destination / "comparison.csv", metrics)
    print(
        len(plans),
        "plans before outcomes",
        sum(quality(p) > 0 for p in plans),
        "pass cost gate",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("results", type=Path)
    a.add_argument("study", type=Path)
    a.add_argument("output", type=Path)
    args = a.parse_args()
    run(args.results, json.loads(args.study.read_text(encoding="utf8")), args.output)
