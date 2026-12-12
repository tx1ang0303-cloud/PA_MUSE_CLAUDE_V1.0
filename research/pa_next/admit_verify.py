"""Independent PA26 decisions and cash checks. No reliance on saved eligibility flags."""

import argparse
import json
import math
from collections import Counter
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path

import numpy as np

from admit import CASES, NEW, POOLS, RULES, dates
from admit_study import label
from allocation import quality
from balance_study import StudyTape
from compare import loadcsv
from edge_verify import validate
from payoff_study import ranking
from safety import exposure
from verify_minute import require, same
from window_verify import capacity


def recompute(r, frame, prices, record):
    t = int(r["end"])
    d = int(r["side"])
    seq = frame[frame[:, 0] <= t]
    pos = int(np.flatnonzero(seq[:, 0] == int(r["extreme_end"]))[0])
    require(seq[-1, 0] == t and pos >= 19 and pos < len(seq) - 1)
    value = lambda x: D(str(x))
    sizes = []
    for j in range(pos - 18, pos + 1):
        h, l, prev = map(value, (seq[j, 2], seq[j, 3], seq[j - 1, 4]))
        sizes.append(max(h - l, abs(prev - l), abs(prev - h)))
    target = value(r["partial"])
    trigger = value(r["entry"])
    gap = d * (target - trigger)
    paid = trigger * (D("0.0005") + D("0.0019") * (1 + d * D("0.0005"))) + target * D(
        "0.0019"
    )
    depth = abs(value(r["edge"]) - value(r["trough"]))
    tr = sum(sizes) / 19
    cap = capacity(prices, t)
    bucket, sign = exposure(r["market"], r["symbol"], d)
    aligned = bucket == r["market"] and r["state"] == str(sign)
    safe = cap >= 90
    shallow = 2 * tr > depth
    wide = paid <= gap / 4
    focus = shallow and safe and wide
    check = dict(
        pooled=True,
        volume=safe,
        cost=wide,
        shallow=shallow,
        liquid=shallow and safe,
        focus=focus,
        breadth=focus and aligned,
    )
    require(int(record["signal"]) == t)
    for key, x in dict(
        gross_room=gap, friction=paid, normal_range=tr, depth=depth, capacity=cap
    ).items():
        same(record[key], float(x))
    active = {k for k in POOLS if check[k] and cap > 0}
    require(all(int(record["ok_" + k]) == int(k in active) for k in POOLS))
    return active


def audit_queue(src, queue, rows, eligible, tape, stats):
    summary = json.loads((queue / "queue.json").read_text())
    for c in CASES:
        y = dates(c)[0]

        def price(k):
            return tape.prices(y, rows[k]["symbol"])[0]

        receipts = loadcsv(queue / (c + "_receipts.csv"))
        states = Counter(r["outcome"] for r in receipts)
        require(
            dict(states) == summary[c]["outcomes"]
            and len(receipts) == summary[c]["requests"]
        )
        for row in receipts:
            a, b = row["old"], row["new"]
            x, z = ranking(rows[a], "floor"), ranking(rows[b], "floor")
            current, ack = int(row["start"]), int(row["ack"])
            require(x.end == z.end <= current and ack == current + 60 < z.expiry)
            require(
                quality(z) > quality(x)
                and "focus" in eligible[a]
                and "focus" in eligible[b]
            )

            def crossed(p):
                data = price(p.key)
                i, j = data[:, 0].searchsorted([p.end, ack])
                return any(
                    v > 0 and (h >= p.entry if p.side == 1 else l <= p.entry)
                    for t, o, h, l, c, v in data[i:j]
                )

            require(crossed(x) == (row["outcome"] == "uncertain"))
            if row["outcome"] == "confirmed":
                require(not crossed(z) and capacity(price(b), ack) >= 90)

            def amounts(p, prefix):
                start = p.entry * (1 + 0.0005 * p.side)
                notion = float(row[prefix + "margin"])
                point = notion / (1.001 * p.entry)
                sl = p.stop - 0.01 * p.side * p.entry
                loss = point * (p.side * (start - sl) + 0.0019 * (start + sl))
                gains = [
                    0.5 * point * (p.side * (q - start) - 0.0014 * (start + q))
                    for q in (p.partial, p.target)
                ]
                return (loss, *gains)

            old = amounts(x, "old_")
            for prefix in (
                ["request_", ""] if row["outcome"] == "confirmed" else ["request_"]
            ):
                current = amounts(z, prefix)
                require(
                    current[0] <= old[0] + 1e-9
                    and min(current[i] - old[i] for i in (1, 2)) > 0
                )
            stats["receipts"] += 1
        for i in range(16):
            for policy in ("fifo", "bounded"):
                name = f"{c}_{i}_{policy}"
                decisions = loadcsv(queue / (name + "_decisions.csv"))
                trades = {r["key"]: r for r in loadcsv(queue / (name + ".csv"))}
                for o in decisions:
                    k = o["key"]
                    require("focus" in eligible[k] and rows[k]["period"] == y)
                    at = int(o.get("submitted_at", o["signal"]))
                    require(
                        int(o["signal"]) <= at < int(rows[k]["expiry"])
                        and capacity(price(k), at) >= 90
                    )
                    if k in trades:
                        require(int(trades[k]["entry_time"]) >= at)
                stats["queue_orders"] += len(decisions)
                stats["arrival_accounts"] += 1


def audit(src, out, queue, prior):
    rows = loadcsv(src / "plans.csv")
    records = {r["key"]: r for r in loadcsv(out / "decisions.csv")}
    require(len(records) == len(rows))
    decisions = {}
    stats = Counter()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        with np.load(src / "frames.npz") as z:
            frames = dict(z)
        for r in rows:
            y, s, k = r["period"], r["symbol"], r["key"]
            decisions[k] = recompute(
                r, frames[y + "_" + s], tape.prices(y, s)[0], records[k]
            )
            stats["focus_signals"] += int("focus" in decisions[k])
        audit_queue(src, queue, {r["key"]: r for r in rows}, decisions, tape, stats)

    def select(r, c, m):
        return (
            r["period"] == ("2026" if c == "whole" else c) and m in decisions[r["key"]]
        )

    stats.update(
        validate(src, out, prior, cases=CASES, groups=POOLS, rules=RULES, select=select)
    )
    for c in CASES:
        if c in NEW:
            continue
        for rule in ("reserve", "cut"):
            for ext in (
                ".csv",
                "_decisions.csv",
                "_occupancy.csv",
                "_legs.csv",
                "_daily.csv",
            ):
                n = label(c, "pooled", rule) + ext
                require((out / n).read_bytes() == (prior / n).read_bytes())
                stats["prior_account_files"] += 1
    report = json.loads((out / "admissions.json").read_text())
    for n, v in report["accounts"].items():
        c, pool, rule, _ = n.split("_")
        total = lambda p: math.fsum(
            float(r["stress"]) for r in loadcsv(out / (label(c, p, rule) + ".csv"))
        )
        same(v["vs_raw"]["total"]["delta"], total(pool) - total("pooled"))
    return dict(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "out", "queue", "prior", "report"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    result = audit(a.src, a.out, a.queue, a.prior)
    with a.report.open("x") as f:
        json.dump(result, f, indent=1)
    print(result)
