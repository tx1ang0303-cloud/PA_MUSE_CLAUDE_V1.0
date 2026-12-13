"""Verify chronological separation, neighbor selection, two costs and paired account ledgers."""

import json
from collections import defaultdict
from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np

from allocation import quality
from analog import MODES, NAMES, QUEUE, RULES, K
from analog_space import isolate, requests, space
from analog_study import BOUNDS, FEES, calibrate, collect, select, starts
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from depth_extract import DELAYS
from entry_audit import queue
from entry_verify import loss_groups
from follow_verify import guard
from impulse_verify import window
from retest_verify import attribution
from verify_minute import require, same


def vector(p, w):
    a = w[:15]
    high, low = max(a[:, 2]), min(a[:, 3])
    if high == low or min(a[:, 5]) <= 0:
        return None
    d = p.side
    spread = high - low
    delta = abs(a[-1, 4] - p.entry)
    total = d * (p.entry - p.stop)
    paid = p.entry * (1 + 0.0005 * d)
    stop = p.stop - 0.001 * d * p.entry
    unit = d * (p.entry - stop) + 0.0014 * (p.entry + stop)
    rooms = [
        min(1, (d * (x - paid) - 0.0014 * (x + paid)) / (unit * 2))
        for x in [p.partial, p.target]
    ]
    return [
        delta / (delta + spread),
        (a[-1, 4] - a[0, 1]) * d / spread,
        total / (total + 0.0028 * p.entry),
        *rooms,
    ]


def verify_model(tape, db, root, out):
    rows = loadcsv(root / "evidence/forecast.csv")
    book = {(r["key"], r["mode"]): r for r in rows}
    require(len(rows) == len(book) == 2 * len(db.plans))
    groups = defaultdict(list)
    vx = {}
    for k, p in db.plans.items():
        r = db.table[k]
        vec = vector(p, db.windows[k])
        if vec is not None:
            groups[r["source"], p.market].append(k)
            vx[k] = vec
        else:
            require(not any(book[k, m]["members"] for m in MODES))
        for m in MODES:
            f = book[k, m]
            e = db.events[m].get(k)
            require(int(f["actual_fill"]) == int(bool(e)) and int(f["time"]) == p.end)
            if e:
                require(int(f["actual_observed"]) == e["exit_end"] < p.end + 266400)
                if m == "early":
                    guard(
                        p,
                        e,
                        *tape.prices(db.series[k], p.symbol),
                        float(tape.meta[p.symbol]["tickSz"]),
                        "trail",
                    )
            else:
                require(int(f["actual_observed"]) == p.expiry)
            for name, bp in (("net", 14), ("stress", 19)):
                value = e["gross_r"] - e["carry_r"] - e["cost_r"] * bp / 7 if e else 0.0
                same(value, f["actual_" + name])
    checks = []
    for (src, market), keys in groups.items():
        matrix = np.array([vx[k] for k in keys])
        times = np.array([db.plans[k].end for k in keys])
        categories = np.array([db.table[k]["family"] for k in keys])
        require(np.all(np.diff(times) >= 0))
        for i, k in enumerate(keys):
            end = times[i]
            j = times.searchsorted(end - 266400, side="right")
            distances = ((matrix[:j] - matrix[i]) ** 2).sum(axis=1) + 0.25 * (
                categories[:j] != categories[i]
            )
            perm = np.lexsort((np.array(keys[:j], dtype=str), distances))
            picks = {}
            for idx in perm:
                picks.setdefault(times[idx], keys[idx])
                if len(picks) == K:
                    break
            for m in MODES:
                r = book[k, m]
                if len(picks) < K:
                    require(not r["members"] and not r["net"])
                    continue
                members = list(picks.values())
                require(
                    set(r["members"].split()) == set(members)
                    and len(r["members"].split()) == K
                )
                require(
                    int(r["latest"]) == max(picks.keys())
                    and all(int(book[t, m]["actual_observed"]) < end for t in members)
                )
                estimates = []
                for column in ("fill", "net", "stress"):

                    def pull(v):
                        return float(book[v, m]["actual_" + column])

                    values = [pull(v) for v in members]
                    estimate = fsum(values) / K
                    if column == "fill":
                        same(estimate * K, r["filled"])
                    else:
                        same(estimate, r[column])
                        same(
                            fsum(min(x, 0) for x in values) / K,
                            r["debit" if column == "net" else "bad"],
                        )
                        if column == "stress":
                            same((fsum(values) - max(values)) / (K - 1), r["robust"])
                    baseline = fsum(pull(v) for v in keys[:j]) / j
                    estimates.append((column, estimate, baseline, pull(k)))
                checks.append(
                    dict(
                        key=k,
                        sample=r["sample"],
                        source=src,
                        market=market,
                        mode=m,
                        **{
                            field + "_" + post: value
                            for field, x, y, z in estimates
                            for post, value in [("pred", x), ("base", y), ("actual", z)]
                        },
                    )
                )
    export(out / "paired_forecasts.csv", checks)
    calibration = []
    for n in NAMES:
        for m in MODES:
            for source in ("all", "trend", "retest", "stock"):
                data = [
                    r
                    for r in checks
                    if r["sample"] == n
                    and r["mode"] == m
                    and source in ("all", r["source"], r["market"])
                ]
                if not data:
                    continue
                for column in ("fill", "net", "stress"):

                    def avg(post):
                        return fsum(r[column + "_" + post] for r in data) / len(data)

                    def mse(post):
                        return fsum(
                            (r[column + "_" + post] - r[column + "_actual"]) ** 2
                            for r in data
                        ) / len(data)

                    calibration.append(
                        dict(
                            sample=n,
                            mode=m,
                            source=source,
                            metric=column,
                            n=len(data),
                            actual=avg("actual"),
                            forecast=avg("pred"),
                            expanding=avg("base"),
                            error=mse("pred"),
                            reference_error=mse("base"),
                        )
                    )
    export(out / "calibration.csv", calibration)
    print("forecast rows", len(checks), flush=True)


def cash_check(n, label, bp, x, d, tape, data, *, selector=select):
    def read(s):
        return loadcsv(d / f"{label}_{bp}_{s}.csv")

    trades, hist, orders, records = map(read, ("trades", "slots", "orders", "cash"))
    v = selector(data, n, label)
    seq, events = v.seq, v.entries
    plans = loadcsv(d / f"{label}_plans.csv")
    require(
        [
            p.key
            for p in sorted(
                seq,
                key=lambda p: (p.end, v.rank(p) if v.rank else (-quality(p), p.symbol)),
            )
        ]
        == [r["key"] for r in plans]
    )
    require(all(v.modes[r["key"]] == r["mode"] for r in plans))
    indexes = {v["key"]: j for j, v in enumerate(plans)}
    require(
        [indexes[r["key"]] for r in orders] == sorted(indexes[r["key"]] for r in orders)
    )
    allow = {p.key: p for p in seq}
    require(len(allow) == x["signals"])
    ticks = defaultdict(float)
    led = defaultdict(float)
    week = defaultdict(float)
    for r in records:
        t = int(r["time"])
        v = float(r["change"])
        led[r["key"]] += v
        ticks[t] += v
        week[(t - getattr(data, "bounds", BOUNDS)[n][0]) // 604800] += v
    require(
        len(led) == len(trades) == x["n"] and set(led) == {r["key"] for r in trades}
    )
    for i, r in enumerate(read("weeks")):
        same(week[i], r["net"])
    same(fsum(led.values()), x["net"])
    same(fsum(v for v in led.values() if v < 0), x["debit"])
    same(min([0] + list(led.values())), x["worst"])
    high = balance = 500
    for t in sorted(ticks):
        balance += ticks[t]
        high = max(balance, high)
    same(high - balance, x["back"])
    same(high, x["cash_high"])
    live = []
    peak = 0
    for order, slot in zip(orders, hist, strict=True):
        k = order["key"]
        require(k == slot["key"] and k in allow)
        p = allow[k]
        require(int(order["signal"]) == p.end and int(slot["until"]) > p.end)
        live = [u for u in live if u > p.end] + [int(slot["until"])]
        peak = max(peak, len(live))
    require(peak == x["counts"]["peak_slots"] and peak <= 5)
    require(x["streak"] == max([0] + [v["streak"] for v in loss_groups(trades)]))
    marks = []
    peaks = {r["key"]: r for r in read("peaks")}
    for r in trades:
        k = r["key"]
        e = events[k]
        require(
            int(r["entry_time"]) == e["entry_time"]
            and int(r["exit_end"]) == e["exit_end"]
        )
        same(e["entry"], r["entry"])
        same(led[k], r["net"])
        if bp != 14:
            continue
        s = r["symbol"]
        mark = window(r, *tape.prices(data.series[k], s), float(tape.meta[s]["ctVal"]))
        same(mark["peak"], peaks[k]["peak"])
        marks.append(dict(label=label, **mark))
    if bp == 14:
        require(
            sum(r["category"] == "reversed" for r in marks) == x["positive_to_loss"]
        )
    require(
        sum(int(r["first"]) > 0 and float(r["net"]) < 0 for r in trades)
        == x["first_loss"]
    )
    return marks


def review(src, root):
    out = root / "audit"
    out.mkdir()
    result = {}
    book = loadcsv(root / "stock/sensitivity.csv")
    require(len(book) == len(RULES) * len(FEES) * len(DELAYS))
    with StudyTape(src) as tape:
        data = collect(src, tape)
        calibrate(data)
        verify_model(tape, data, root, out)
        tape.prices = lru_cache(None)(tape._fetch)
        for n in NAMES:
            d = root / n
            fees = json.loads((d / "summary.json").read_text())
            rolls = loadcsv(d / "starts.csv")
            proof = {}
            for rule in ("union", "adaptive"):
                v = select(data, n, rule)
                stats, space_map = space(out, n, rule, v.seq, v.grades)
                proof[rule] = stats
                from analog_trace import trace

                lots = isolate(tape, data, v, space_map)
                export(out / f"{n}_{rule}_lots.csv", lots)
                export(
                    out / f"{n}_{rule}_trace.csv",
                    trace(tape, data, root, out, n, rule, lots),
                )
                for arm in (
                    ("union", "lift", "sizedLift")
                    if rule == "union"
                    else ("adaptive", "sizedAdaptive")
                ):
                    export(
                        out / f"{n}_{arm}_requests.csv",
                        requests(root, n, arm, v, space_map),
                    )
            require(
                loadcsv(root / (n + "_queue/union_fills.csv"))
                == loadcsv(root / (n + "_queue/lift_fills.csv"))
                or [
                    r
                    for r in loadcsv(root / (n + "_queue/union_fills.csv"))
                    if r["mode"] == "fifo"
                ]
                == [
                    r
                    for r in loadcsv(root / (n + "_queue/lift_fills.csv"))
                    if r["mode"] == "fifo"
                ]
            )
            audit = queue(root / (n + "_queue"), {}, labels=QUEUE)
            q = json.loads((root / (n + "_queue/check.json")).read_text())
            export(
                out / (n + "_effects.csv"),
                [
                    item
                    for label in QUEUE
                    for item in attribution(root / (n + "_queue"), label)
                ],
            )
            for label, r in audit.items():
                require(all(q[label][k] == v for k, v in r.items()))
                require(
                    q[label]["accepted"]
                    == bool(r["screen"] and q[label]["conversion"]["filled"])
                )
            gates = {}
            marks = []
            for label in RULES:
                x = fees[label + "_14"]
                base = fees["union_14"]
                selected = [fees[label + "_" + str(bp)] for bp in FEES]
                for bp, y in zip(FEES, selected, strict=True):
                    marks.extend(cash_check(n, label, bp, y, d, tape, data))
                samples = [r for r in rolls if r["rule"] == label]
                wins = {}
                for bp in FEES:
                    group = [r for r in samples if int(r["fee"]) == bp]
                    require([r["start"] for r in group] == list(map(iso, starts(n))))
                    same(group[0]["net"], fees[f"{label}_{bp}"]["net"])
                    wins[bp] = sum(float(r["net"]) > 0 for r in group)
                require(
                    all(
                        int(r["slots"]) <= 5
                        and float(r["max_single"]) <= 0.002500001
                        and float(r["max_total"]) <= 0.012500001
                        for r in samples
                    )
                )
                tests = dict(
                    positive=all(r["net"] > 0 for r in selected),
                    starts=wins[14] == len(starts(n)),
                    lower=x["lower"] > 0,
                    robust=all(
                        x["markets"][m]["excluding_best"] > 0
                        for m in (("crypto", "stock") if n == "late" else ("crypto",))
                    ),
                    floors=not any(int(r["breaches"]) for r in samples),
                    after_sale=not any(r["first_loss"] for r in selected),
                    no_cash_return=x["back"] <= 1e-8,
                    no_green_loss=x["positive_to_loss"] == 0,
                )
                if label != "union":
                    tests.update(
                        improved=x["net"] > base["net"],
                        paired=x["paired"]["lower"] > 0,
                        loss=x["debit"] >= base["debit"] - 1e-8,
                        worst=x["worst"] >= base["worst"] - 1e-8,
                        drawdown=x["dd"] <= base["dd"] + 1e-10,
                        back=x["back"] <= base["back"] + 1e-8,
                        streak=x["streak"] <= base["streak"],
                    )
                if n == "late":
                    stress = [r for r in book if r["label"] == label]
                    require(
                        {(int(r["fee"]), int(r["lag"])) for r in stress}
                        == {(bp, t) for bp in FEES for t in DELAYS}
                    )
                    for r in stress:
                        fills = loadcsv(
                            root / "stock" / f"{label}_{r['fee']}_{r['lag']}_trades.csv"
                        )
                        same(fsum(float(v["net"]) for v in fills), r["net"])
                        require(
                            len(fills) == int(r["n"])
                            and int(r["equity"])
                            == sum(v["market"] == "stock" for v in fills)
                        )
                    tests["book"] = all(
                        float(r["net"]) > 0
                        and int(r["equity"]) > 0
                        and not int(r["breaches"])
                        and not int(r["first_loss"])
                        for r in stress
                    )
                gates[label] = dict(
                    total=len(starts(n)),
                    wins=wins,
                    tests=tests,
                    passed=all(tests.values()),
                )
            export(out / (n + "_marks.csv"), marks)
            result[n] = dict(
                **proof,
                accounts=len(rolls),
                marks=len(marks),
                gates=gates,
                queue={k: v["accepted"] for k, v in q.items()},
            )
            print(n, proof, len(rolls), len(marks), flush=True)
    summary = {
        label: all(result[n]["gates"][label]["passed"] for n in NAMES)
        for label in RULES
    }
    replace = {label: all(result[n]["queue"][label] for n in NAMES) for label in QUEUE}
    (out / "check.json").write_text(
        json.dumps(
            dict(samples=result, passed=summary, replace=replace),
            indent=1,
            allow_nan=False,
        )
    )
    print(summary, replace)


if __name__ == "__main__":
    import sys

    review(*map(Path, sys.argv[1:]))
