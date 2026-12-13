"""Separate exit quality at fixed quantities from effects of changed account balances."""

import json
import sys
from collections import defaultdict
from math import fsum
from pathlib import Path

from attempt_pool import MODES, SPAN, Union
from attempt_study import RULES
from balance_study import StudyTape
from chain_cash import postings
from chain_check import resample, verify_positions
from compare import export, loadcsv
from verify_minute import require, same
from window_costs import concentration


def match(tape, groups, pool, *, modes=MODES, wave=False):
    events = {m: {} for m in modes}
    tags = {}
    for folder in groups:
        d = folder / "evidence"
        data = json.loads((d / "events.json").read_text())
        for m in modes:
            require(not set(events[m]) & set(data[m]))
            events[m].update(data[m])
        tags.update({r["key"]: r["period"] for r in loadcsv(d / "plans.csv")})
    base = loadcsv(pool / ("plain_14_trades.csv" if wave else "double_0_deals.csv"))
    details = []
    comparison = []
    for m in modes:
        label = "double" if m == "plain" else "double_" + m
        actual = {
            r["key"]: r
            for r in loadcsv(
                pool / (m + "_14_trades.csv" if wave else label + "_0_deals.csv")
            )
        }
        trades = []
        for x in base:
            k = x["key"]
            e = events[m][k]
            require(
                e["entry_time"] == int(x["entry_time"])
                and e["entry"] == float(x["entry"])
            )
            qty = float(x["qty"])
            trade = dict(e, qty=qty, risk=float(x["risk"]))
            rows = postings(
                trade,
                *tape.prices(tags[k], x["symbol"]),
                float(tape.meta[x["symbol"]]["ctVal"]),
                14,
            )
            net = fsum(cash for _, _, cash in rows)
            same(net, trade["risk"] * e["stress_r"])
            if m == "plain":
                same(net, x["net"])
            trades.append(dict(trade, net=net))
        _, _, peaks, risk = verify_positions(
            trades, events[m], tape, tags, 14, [], bounds=SPAN
        )
        for t, p in zip(trades, peaks, strict=True):
            k = t["key"]
            require(k == p["key"])
            details.append(
                {
                    "mode": m,
                    "key": k,
                    "market": t["market"],
                    "entry_time": t["entry_time"],
                    "qty": t["qty"],
                    "net": t["net"],
                    "peak": p["peak"],
                    "returned": p["peak"] - max(0, t["net"]),
                    "first": t["first"],
                    "trim": t["trim"],
                    "exit_end": t["exit_end"],
                    "reason": t["reason"],
                    "wait": t.get("wait_reason", ""),
                    "actual": actual.get(k, {}).get("net", ""),
                }
            )
        summary = concentration(trades)
        amount = fsum(float(t["net"]) for t in actual.values())
        comparison.append(
            dict(
                mode=m,
                **summary,
                **risk,
                worst=min(t["net"] for t in trades),
                returned=fsum(max(0, p["peak"] - max(0, p["net"])) for p in peaks),
                actual=amount,
                allocation=amount - summary["net"],
                common=len(set(actual) & {x["key"] for x in base}),
            )
        )
    export(pool / "matched.csv", details)
    export(pool / "fixed.csv", comparison)


def audit(pool):
    rows = loadcsv(pool / "summary.csv")
    require(len(rows) == 9 + 18 * len(RULES))
    require(
        len({(r["label"], r["bp"], r["lag"], r["start"]) for r in rows}) == len(rows)
    )
    for r in rows:
        require(
            int(r["slots"]) <= 5
            and float(r["max_single"]) <= 0.002500001
            and float(r["max_total"]) <= 0.012500001
        )
        if (
            int(r["bp"]) != 14
            or int(r["start"]) != SPAN[0]
            or int(r["lag"]) not in (0, 250)
        ):
            continue

        def read(kind, r=r):
            return loadcsv(pool / (r["label"] + "_" + r["lag"] + "_" + kind + ".csv"))

        deals = read("deals")
        peaks = read("peaks")
        slots = read("slots")
        orders = read("orders")
        entries = defaultdict(list)
        bytime = defaultdict(list)
        for a in read("cash"):
            entries[a["key"]].append(float(a["change"]))
            bytime[int(a["time"])].append(float(a["change"]))
        require(
            len(entries) == len(deals) == int(r["n"])
            and len(slots) == len(orders) == int(r["orders"])
        )
        active = []
        highest = 0
        for order, q in zip(orders, slots, strict=True):
            t = int(order["signal"])
            require(order["key"] == q["key"] and int(q["until"]) > t)
            active = [a for a in active if a[0] > t] + [
                (int(q["until"]), order["symbol"])
            ]
            highest = max(highest, len(active))
            require(len(active) == len({s for _, s in active}) <= 5)
        require(int(r["slots"]) == highest)
        for t, p in zip(deals, peaks, strict=True):
            require(t["key"] == p["key"] and not (int(t["first"]) and int(t["trim"])))
            same(fsum(entries[t["key"]]), t["net"])
            same(t["net"], p["net"])
        cash = high = 500
        for stamp in sorted(bytime):
            cash += fsum(bytime[stamp])
            high = max(cash, high)
        same(high - cash, r["back"])
        same(cash - 500, r["net"])
        same(fsum(min(0, float(t["net"])) for t in deals), r["debit"])
        same(
            fsum(max(0, float(t["peak"]) - max(0, float(t["net"]))) for t in peaks),
            r["returned"],
        )
        require(
            sum(float(t["peak"]) > 1e-8 and float(t["net"]) < 0 for t in peaks)
            == int(r["positive_to_loss"])
        )
        require(
            sum(int(t["first"]) > 0 and float(t["net"]) < 0 for t in deals)
            == int(r["first_loss"])
        )


def vs_parent(pairs, pool):
    comparisons = []
    for child, parent in pairs:
        for folder in sorted(child.glob("*/starts.csv")):
            n = folder.parent.name
            d = parent / n
            base = json.loads((d / "summary.json").read_text())["aligned_14"]
            measures = json.loads((folder.parent / "summary.json").read_text())

            def weeks(d, k):
                return [float(x["net"]) for x in loadcsv(d / (k + "_14_weeks.csv"))]

            control = weeks(d, "aligned")
            for name in RULES:
                v = measures[name + "_14"]
                change = [
                    x - y
                    for x, y in zip(weeks(folder.parent, name), control, strict=True)
                ]
                import numpy as np

                lower = resample(np.array(change))["lower"]
                same(fsum(change), v["net"] - base["net"])
                comparisons.append(
                    {
                        "group": child.name,
                        "period": n,
                        "label": name,
                        "net": v["net"],
                        "base": base["net"],
                        "delta": fsum(change),
                        "lower": lower,
                        "losses": v["debit"] - base["debit"],
                        "worst": v["worst"] - base["worst"],
                        "red": v["positive_to_loss"] - base["positive_to_loss"],
                        "back": v["back"] - base["back"],
                        "streak": v["streak"] - base["streak"],
                        "drawdown": v["dd"] - base["dd"],
                    }
                )
    export(pool / "parent.csv", comparisons)


if __name__ == "__main__":
    src, extra, original, additional, pool, parent, control = map(Path, sys.argv[1:])
    with StudyTape(src) as t, StudyTape(extra) as u:
        audit(pool)
        match(Union(t, u), (original, additional), pool)
        vs_parent([(original, parent), (additional, control)], pool)
    print("Independent continuous account and matched checks passed.")
