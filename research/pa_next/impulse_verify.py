"""Independent wave reconstruction, account outcome and replacement audits."""

import json
import math
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from entry_audit import sample
from impulse import ARRIVALS, POLICIES
from verify_minute import require, same


def num(x):
    return Decimal(str(x))


def reconstruct(p, b):
    # Use record indices, then locate the first closed correction between records.
    (left,) = np.flatnonzero(b[:, 0] == p.wave_start)
    (anchor,) = np.flatnonzero(b[:, 0] == p.extreme_end)
    (right,) = np.flatnonzero(b[:, 0] == p.end)
    require(anchor - left == 19 and 1 <= right - anchor <= 8)
    z = b[left : right + 1]
    require(all(v > 0 for v in z[:, 5]) and np.all(np.diff(z[:, 6]) == 1))
    records = []
    for i in range(1, 19):
        if p.side == 1:
            breakout = z[i, 2] > max(z[:i, 2])
        else:
            breakout = z[i, 3] < min(z[:i, 3])
        if breakout:
            records.append(i)
    turns = []
    for a, end in zip(records, records[1:] + [19]):
        for j in range(a + 1, end):
            if (
                p.side * (z[j, 2] - z[j - 1, 2]) < 0
                and p.side * (z[j, 3] - z[j - 1, 3]) < 0
            ):
                turns.append(str(int(z[j, 0])))
                break
    if p.side == 1:
        level = max(z[:19, 2])
        trough = min(z[20:, 3])
        gap = level < trough
        thrust = all(
            z[t, 4] > max(z[t - 1, 4], z[t, 1])
            and num(z[t, 2]) - num(z[t, 4]) <= num(z[t, 4]) - num(z[t, 3])
            for t in (18, 19)
        )
    else:
        level = min(z[:19, 3])
        trough = max(z[20:, 2])
        gap = level > trough
        thrust = all(
            z[t, 4] < min(z[t - 1, 4], z[t, 1])
            and num(z[t, 2]) - num(z[t, 4]) >= num(z[t, 4]) - num(z[t, 3])
            for t in (18, 19)
        )
    early = len(turns) < 2
    return dict(
        stamp=p.end,
        anchor=p.extreme_end,
        symbol=p.symbol,
        side=p.side,
        market=p.market,
        setup=p.setup,
        gap=int(gap),
        thrust=int(thrust),
        early=int(early),
        turns="|".join(turns),
        push=len(turns) + 1,
        impulse=int(early and (gap or thrust)),
        focus=1,
        prefer=1,
        prior_level=level,
        pullback=trough,
    )


def window(r, prices, rates, unit):
    # Reprice remaining size at every minute close and use actual final execution.
    d = int(r["side"])
    entry = float(r["entry"])
    qty = float(r["qty"]) * unit
    i, j = int(r["entry_time"]), int(r["exit_end"])
    first, trim = int(r["first"]), int(r["trim"])
    require(
        not (first and trim) and d * (float(r["stop"]) - float(r["initial_stop"])) >= 0
    )
    half = first or trim
    fee = 0.0014
    block = prices[prices[:, 0].searchsorted(i) : prices[:, 0].searchsorted(j)]
    require(list(block[:, 0]) == list(range(i, j, 60)))
    settlements = {int(t): rate for t, rate in rates if i < t < j}
    actual = peak = 0.0
    gross = carry = 0.0
    fees = fee * entry * qty
    left = qty
    green = 0
    top = 0
    for t, o, h, l, c, v in block:
        stamp = int(t)
        if stamp in settlements:
            carry -= d * left * o * settlements[stamp]
        if half == stamp:
            price = float(r["half"] if first else r["trim_px"])
            left = qty / 2
            gross += left * d * (price - entry)
            fees += left * fee * price
        px = float(r["final_px"]) if stamp + 60 == j else c
        before = gross + left * d * (px - entry)
        cost = fees + left * px * fee
        actual = before + carry - cost
        if actual > 1e-8 and not green:
            green = stamp + 60
        if actual > peak:
            peak = actual
            top = stamp + 60
    same(actual, r["net"])
    return dict(
        key=r["key"],
        symbol=r["symbol"],
        side=d,
        market=r["market"],
        start=i,
        end=j,
        half=half,
        stage="target" if first else "cut" if trim else "single",
        gross=before,
        fees=cost,
        funding=carry,
        net=actual,
        first_positive=green,
        high_at=top,
        peak=peak,
        category=(
            "win"
            if actual > 0
            else "even"
            if actual == 0
            else "reversed"
            if green
            else "never"
        ),
    )


def split(rows):
    total = lambda name: math.fsum(x[name] for x in rows)
    parts = {
        k: dict(n=len(a), net=math.fsum(x["net"] for x in a))
        for k in ("win", "even", "reversed", "never")
        for a in [[x for x in rows if x["category"] == k]]
    }
    return dict(
        n=len(rows),
        gross=total("gross"),
        fees=total("fees"),
        funding=total("funding"),
        net=total("net"),
        parts=parts,
        flat_if_reversed=total("net") - parts["reversed"]["net"],
        peak_if_reversed=total("net")
        + math.fsum(x["peak"] - x["net"] for x in rows if x["category"] == "reversed"),
    )


def queue_diagnostic(d, q, grades):
    records = {}
    for mode in ARRIVALS:
        fills = {
            (r["seed"], r["mode"], r["key"]): float(r["net"])
            for r in loadcsv(q / (mode + "_fills.csv"))
        }
        requests = loadcsv(q / (mode + "_requests.csv"))
        decisions = Counter()
        new = []
        both = 0
        for r in requests:
            old = r["old"]
            neo = r["new"]
            x, y = grades[old], grades[neo]
            require(
                int(r["old_score"])
                == int(x["score"])
                < int(y["score"])
                == int(r["new_score"])
            )
            require(
                x["stamp"] == y["stamp"]
                and int(x["stamp"])
                <= int(r["start"])
                < int(r["ack"])
                < int(x["stamp"]) + 900
            )
            if mode == "impulse":
                require(x["impulse"] == y["impulse"] == "1")
            if mode == "upgrade":
                require(x["impulse"] == "0" and y["impulse"] == "1")
            decisions[r["outcome"]] += 1
            label = r["seed"], "swap", neo
            if label in fills:
                require(r["outcome"] == "confirmed")
                new.append(label)
                both += int((r["seed"], "fifo", old) in fills)
        require(len(new) == len(set(new)))
        records[mode] = dict(
            results=decisions,
            filled=len(new),
            distinct=len({k for _, _, k in new}),
            matched=both,
            stock=sum(
                "stock" in (grades[r["old"]]["market"], grades[r["new"]]["market"])
                for r in requests
            ),
        )
    return records


def review(src, bank, d, q, prior, depth, out, *, bridge=False):
    result = sample(d, q, prior, depth, impulse=True, bridge=bridge)
    prices, _, _, pools = load(src, bank)
    seq = pools["focus"][0]
    grades = loadcsv(d / "evidence.csv")
    with np.load(src / "frames.npz") as f:
        panels = dict(f)
    for p, row in zip(seq, grades, strict=True):
        require(p.key == row["key"])
        expected = reconstruct(p, panels[prices[p.key] + "_" + p.symbol])
        for k, v in expected.items():
            require(str(v) == row[k])
    ratings = {v["key"]: v for v in grades}
    require(len(ratings) == len(seq))
    result["checks"]["signals"] = len(grades)
    result["conversion"] = queue_diagnostic(d, q, ratings)
    sets = json.loads((d / "summary.json").read_text())
    analysis = {}
    details = []
    for name in sets:
        mode = name.split("_")[0]
        orders = loadcsv(d / (name + "_orders.csv"))

        def rank(v):
            r = ratings[v["key"]]
            return (
                int(v["signal"]),
                -int(r["impulse"]) if mode == "prefer" else 0,
                -int(r["score"]),
                r["symbol"],
            )

        require(orders == sorted(orders, key=rank))
        require(all(int(v["score"]) == int(ratings[v["key"]]["score"]) for v in orders))
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for policy in POLICIES:
            name = policy + "_14_0"
            fills = loadcsv(d / (name + "_trades.csv"))
            peaks = {v["key"]: v for v in loadcsv(d / (name + "_peaks.csv"))}
            rows = []
            for r in fills:
                s = r["symbol"]
                k = r["key"]
                a, f = tape.prices(prices[k], s)
                v = window(r, a, f, float(tape.meta[s]["ctVal"]))
                same(v["peak"], peaks[k]["peak"])
                same(v["net"], peaks[k]["net"])
                rows.append(v)
                details.append(dict(policy=policy, **v))
            require(len(peaks) == len(fills))
            total = split(rows)
            same(total["net"], sets[name]["net"])
            require(total["parts"]["reversed"]["n"] == sets[name]["positive_to_loss"])
            analysis[policy] = total
    result["profit"] = analysis
    export(out, details)
    return result


def main(root, bridge, bank, past, fq, middle, mq, late, oq, depth, out):
    out.mkdir()
    checks = dict(
        past=review(
            root / "earlier",
            root / "early_bank",
            past,
            fq,
            root / "fresh",
            None,
            out / "past.csv",
        ),
        middle=review(
            bridge, bank, middle, mq, None, None, out / "middle.csv", bridge=True
        ),
        late=review(
            root / "inputs",
            root / "bank",
            late,
            oq,
            root / "old",
            depth,
            out / "late.csv",
        ),
    )
    passed = {
        k: all(c["gates"][k]["passed"] for c in checks.values()) for k in POLICIES
    }
    swaps = {k: all(c["queue"][k]["screen"] for c in checks.values()) for k in ARRIVALS}
    print([v["checks"] for v in checks.values()], passed, swaps)
    (out / "check.json").write_text(
        json.dumps(
            dict(**checks, accepted=passed, swaps=swaps), indent=1, allow_nan=False
        )
    )


if __name__ == "__main__":
    import sys

    main(*map(Path, sys.argv[1:]))
