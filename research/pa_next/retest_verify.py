"""Offline second calculation. Verify structure, fills, exposure, cash and queue exports."""

import json
from collections import defaultdict
from decimal import Decimal as D
from functools import lru_cache
from math import ceil, floor, fsum
from pathlib import Path

import numpy as np

from archive import utc
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from depth_extract import DELAYS
from entry_audit import queue
from entry_verify import loss_groups
from follow_verify import clocks, guard
from impulse_verify import window
from retest_queue import LABELS, prepare
from retest_source import COINS, DATES, STOCKS
from retest_study import ARMS, FEES, policy, starts
from verify_minute import require, same
from window_verify import capacity


def dec(v):
    return D(str(v))


def measure(side, entry, stop, a, b):
    x, y, p, q = map(dec, (entry, stop, a, b))
    d = side
    slip = D("0.0005")
    rate = D("0.0014")
    dist = d * (x - y)
    if min(x, y, p, q) <= 0 or dist < D("0.0042") * (x + y) or d * (q - p) <= 0:
        return 0
    if d * (q - x) - rate * (q + x) < dist + rate * (x + y):
        return 0
    fill = x * (1 + d * slip)
    bad = y - d * slip * 2 * x
    risk = d * (x - bad) + rate * (x + bad)
    if min(bad, risk) <= 0:
        return 0
    rooms = [(d * (z - fill) - rate * (z + fill)) / risk for z in (p, q)]
    return int(50 * sum(min(D(2), r) for r in rooms)) if rooms[0] >= D("0.5") else 0


def candidates(z, n, tick, stock):
    """Start from every five-bar strict extreme, then look for its first retest."""
    t, o, h, l, c, v, seq, cut = z.T
    start, end = DATES[n]
    for d in (1, -1):
        hi, lo = (h, l) if d > 0 else (-l, -h)
        pivots = [
            i
            for i in range(2, len(t) - 2)
            if lo[i] < min(lo[i - 2], lo[i - 1], lo[i + 1], lo[i + 2])
        ]
        for i in pivots:
            j = next(
                (k for k in range(i + 3, min(i + 13, len(t))) if lo[k] <= lo[i]), None
            )
            if j is None or j < 23 or not start <= t[j] < end:
                continue
            if stock and (t[j] + 3600 > cut[j] or cut[j] >= end):
                continue
            if not stock and t[j] + 266400 > end:
                continue
            if (
                d * c[j] <= lo[i]
                or d * (c[j] - o[j]) <= 0
                or d * (2 * dec(c[j]) - dec(h[j]) - dec(l[j])) < 0
            ):
                continue
            if any(
                lo[k] < min(lo[k - 2], lo[k - 1], lo[k + 1], lo[k + 2])
                for k in range(i + 1, j - 2)
            ):
                continue
            if any(v[k] <= 0 or h[k] > 1.30 * l[k] for k in range(j - 23, j + 1)):
                continue
            if any(
                seq[k] != seq[k - 1] + 1 or abs(o[k] / c[k - 1] - 1) > 0.3
                for k in range(j - 22, j + 1)
            ):
                continue
            b = max(range(i + 1, j), key=hi.__getitem__)
            if cut[b] != cut[j]:
                continue
            top, bottom = max(hi[i - 10 : i]), min(lo[i - 10 : i])
            tag = "mixed"
            if top < hi[b] and bottom < lo[i]:
                tag = "flag"
            if top > hi[b] and bottom > lo[i]:
                tag = "lower"
            x = d * tick * (ceil(dec(hi[j]) / tick) + 1)
            stop = d * tick * (floor(dec(lo[j]) / tick) - 1)
            tp = d * tick * floor(dec(hi[b]) / tick)
            runner = d * tick * floor((2 * dec(hi[b]) - dec(lo[i])) / tick)
            score = measure(d, x, stop, tp, runner)
            if score:
                yield dict(
                    end=int(t[j]),
                    side=d,
                    entry=x,
                    stop=stop,
                    partial=tp,
                    target=runner,
                    wave_start=int(t[i]),
                    extreme_end=int(t[b]),
                    family=tag,
                    score=score,
                    previous_high=d * top,
                    previous_low=d * bottom,
                    edge=d * lo[i],
                    peak=d * hi[b],
                )


def check_set(tape, src, n, choices, plans, events, d):
    rows = [r for r in loadcsv(src / "signals.csv") if r["period"] == n]
    observed = {(r["symbol"], int(r["end"])): r for r in rows}
    require(len(observed) == len(rows))
    valid = set()
    with np.load(src / "frames.npz") as arrays:
        for s in COINS + (STOCKS if n == "late" else []):
            z = arrays[n + "_" + s]
            for proof in candidates(z, n, dec(tape.meta[s]["tickSz"]), s in STOCKS):
                t = proof["end"]
                r = observed.pop((s, t))
                for field, v in proof.items():
                    if field == "family":
                        require(r[field] == v)
                    else:
                        require(dec(r[field]) == dec(v))
                ok = n != "new" or (
                    utc("2022-01-17T08:00") <= 1000 * t
                    and (
                        1000 * (t + 266400) <= utc("2022-02-22T16:00")
                        or 1000 * t >= utc("2022-02-26T08:00")
                    )
                )
                require(int(r["coverage"]) == int(ok))
                if not ok:
                    continue
                a, f = tape.prices(n, s)
                l = a[:, 0].searchsorted(t - 900)
                block = a[l : l + 30]
                require(np.array_equal(block[:, 0], np.arange(t - 900, t + 900, 60)))
                if capacity(block, t) >= 90:
                    valid.add(r["key"])
    require(not observed and valid == set(plans) == set(choices))
    hist = loadcsv(d / "clocks.csv")
    require(len(hist) == len({(r["mode"], r["key"]) for r in hist}) == len(valid) * 3)
    for r in hist:
        k = r["key"]
        p = plans[k]
        a, f = tape.prices(n, p.symbol)
        i = a[:, 0].searchsorted(p.end)
        confirm = r["mode"] == "confirmed"
        _, arm, hit, reason, cap = clocks(
            p, a[i - 15 : i + 15], "confirm" if confirm else "focus"
        )
        broken = next(
            (
                int(t)
                for t, o, h, l, c, v in a[i : i + 15]
                if v
                and (l <= p.stop if p.side == 1 else h >= p.stop)
                and (not hit or t <= hit)
            ),
            0,
        )
        if not confirm and broken and broken != hit:
            hit, reason = 0, "broken"
        same(cap, r["cap"])
        require(
            (arm, hit, broken, reason, hit + 60 if hit else p.expiry)
            == (
                int(r["arm"]),
                int(r["hit"]),
                int(r["adverse"]),
                r["reason"],
                int(r["release"]),
            )
        )
        e = events[r["mode"]].get(k)
        require(int(r["executed"]) == int(bool(e)))
        if not e:
            continue
        require(
            e["entry_time"] == hit
            and hit >= arm > 0
            and p.side * (e["stop"] - p.stop) >= 0
        )
        require(0 <= p.side * (e["entry"] / p.entry - 1) <= 0.000500001)
        tick = float(tape.meta[p.symbol]["tickSz"])
        for price in ("entry", "initial_stop", "half", "target"):
            require(dec(e[price]) % dec(tick) == 0)
        if r["mode"] == "protected":
            guard(p, e, a, f, tick, "trail")
    return dict(
        raw=len(rows),
        covered=sum(int(r["coverage"]) for r in rows),
        watch=len(valid),
        clocks=len(hist),
    )


def contrast(choices, events):
    regular = events["normal"]
    protected = events["protected"]
    require(set(regular) == set(protected))
    out = []
    for k, e in regular.items():
        f = protected[k]
        require(
            all(
                e[field] == f[field]
                for field in ("entry", "unit", "entry_time", "initial_stop")
            )
        )

        def net(v):
            same(v["gross_r"] - v["cost_r"] - v["carry_r"], v["net_r"])
            return v["net_r"] - v["cost_r"]

        x, y = net(e), net(f)
        out.append(
            dict(
                key=k,
                family=choices[k]["family"],
                market=e["market"],
                gross=e["gross_r"],
                cost=2 * e["cost_r"],
                funding=-e["carry_r"],
                regular=x,
                protected=y,
                delta=y - x,
                early=int(f["exit_end"] < e["exit_end"]),
                first=int(bool(e["first"])),
                retained=int(bool(f["first"])),
                confirmed=int(k in events["confirmed"]),
            )
        )
    return out


def cash_check(n, label, bp, x, d, tape, data):
    def read(s):
        return loadcsv(d / f"{label}_{bp}_{s}.csv")

    trades, hist, orders, records = map(read, ("trades", "slots", "orders", "cash"))
    seq, events, _ = policy(label, data)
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
        week[(t - DATES[n][0]) // 604800] += v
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
        mark = window(r, *tape.prices(n, s), float(tape.meta[s]["ctVal"]))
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


def attribution(folder, label):
    """Keep the cancelled slot and later consequences distinct, per arrival path."""

    def read(k):
        return loadcsv(folder / (label + "_" + k + ".csv"))

    pairs, attempts, fills = map(read, ("paired", "requests", "fills"))
    details = []
    for row in pairs:
        seed = row["seed"]
        old, new = (
            {
                r["key"]: float(r["net"])
                for r in fills
                if r["seed"] == seed and r["mode"] == m
            }
            for m in ("fifo", "swap")
        )
        retired = {
            r["old"]
            for r in attempts
            if r["seed"] == seed and r["outcome"] != "uncertain"
        }
        proposed = {
            r["new"]
            for r in attempts
            if r["seed"] == seed and r["outcome"] == "confirmed"
        }
        require(not retired & new.keys())
        for k in sorted(old.keys() | new.keys()):
            v = new.get(k, 0) - old.get(k, 0)
            if k in old and k in new and v == 0:
                continue
            reason = (
                "resize"
                if k in old and k in new
                else ("removed" if k in retired else "other_lost")
                if k in old
                else ("inserted" if k in proposed else "other_new")
            )
            details.append(
                dict(
                    label=label,
                    seed=seed,
                    key=k,
                    source=reason,
                    fifo=old.get(k, 0),
                    swap=new.get(k, 0),
                    delta=v,
                )
            )
        same(fsum(v["delta"] for v in details if v["seed"] == seed), row["delta"])
    return details


def review(src, root):
    out = root / "audit"
    out.mkdir(exist_ok=True)
    result = {}
    book = loadcsv(root / "stock/sensitivity.csv")
    require(len(book) == len(ARMS) * len(FEES) * len(DELAYS))
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for n in DATES:
            d = root / n
            fees = json.loads((d / "summary.json").read_text())
            rolls = loadcsv(d / "starts.csv")
            data = prepare(d)
            proof = check_set(tape, src, n, data[0], data[1], data[4], d)
            pairs = contrast(data[0], data[4])
            export(out / (n + "_pairs.csv"), pairs)
            audit = queue(root / (n + "_queue"), {}, labels=LABELS)
            q = json.loads((root / (n + "_queue/check.json")).read_text())
            export(
                out / (n + "_effects.csv"),
                [
                    item
                    for label in LABELS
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
            for label in ARMS:
                x = fees[label + "_14"]
                base = fees["all_14"]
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
                if label != "all":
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
                paths=len(pairs),
                accounts=len(rolls),
                marks=len(marks),
                gates=gates,
                queue={k: v["accepted"] for k, v in q.items()},
            )
            print(n, proof, len(pairs), len(rolls), len(marks), flush=True)
    summary = {
        label: all(result[n]["gates"][label]["passed"] for n in DATES) for label in ARMS
    }
    replace = {label: all(result[n]["queue"][label] for n in DATES) for label in LABELS}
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
