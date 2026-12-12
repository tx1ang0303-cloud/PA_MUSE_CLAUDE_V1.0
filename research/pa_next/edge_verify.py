"""PA25 independent timeline, size, target, funding and cash-flow checks."""

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from compare import loadcsv
from edge_study import CASES, HORIZONS, POOLS, RULES, annotate, flows, matches
from exits import grid
from legs_inputs import rates
from legs_verify import signals
from payoff_study import ranking
from regime_study import replay
from retention_verify import check_reserves, verify_clock
from stage_verify import path
from verify_minute import require, same
from window_verify import account, capacity


def verify_cut(e, p, a, f):
    t = e["trim"]
    stamp = e["cut_signal"]
    require(
        e["overlay"] in ("cut", "both", "staged", "instant", "reject")
        and e["first"] == 0
    )
    require(stamp % 900 == 0 and e["entry_time"] + 900 <= stamp <= t < e["exit_end"])
    i, j, k = a[:, 0].searchsorted([e["entry_time"], stamp, t])
    require(
        a[j - 1, 0] + 60 == stamp and a[j - 1, 5] > 0 and a[k, 0] == t and a[k, 5] > 0
    )
    require((a[j:k, 5] == 0).all())
    same(e["trim_px"], a[k, 1])

    def pnl(px, until):
        fees = f[(f[:, 0] > a[i, 0]) & (f[:, 0] <= until)]
        carry = math.fsum(amt * a[a[:, 0].searchsorted(ts), 1] for ts, amt in fees)
        require(p.side * (px - p.entry) < 0)
        return p.side * (px - e["entry"] - carry) - 0.0014 * (px + e["entry"])

    require(pnl(a[j - 1, 4], stamp - 60) <= -0.5 * e["unit"] + 1e-10 * p.entry)
    require(pnl(a[k, 1], t) < 0 and p.side * (a[k, 1] - p.stop) > 0)
    require(not e["milestone"] or e["milestone"] >= t)


def validate(
    src,
    out,
    prior,
    *,
    cases=CASES,
    groups=POOLS,
    rules=RULES,
    select=matches,
    paths_only=False,
    all_signals=None,
):
    rows = loadcsv(src / "plans.csv")
    table = {r["key"]: r for r in rows}
    require(len(table) == len(rows))
    annotate(src, rows)
    stats = Counter()
    pending = {r["key"]: r for r in loadcsv(out / "pending.csv")}
    events = json.loads((out / "events.json").read_text())
    if not paths_only:
        summary = json.loads((out / "results.json").read_text())
        require(
            set(summary)
            == {f"{c}_{p}_{r}_shock" for c in cases for p in groups for r in rules}
        )
    seen = set()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        signals(src, tape, table if all_signals is None else all_signals, stats)
        require(set(pending) == {r["key"] for r in rows if float(r["volume_cap"]) > 0})
        for k, r in table.items():
            p = ranking(r, "floor")
            a, f = tape.prices(r["period"], p.symbol)
            cap = capacity(a, p.end)
            same(r["volume_cap"], cap)
            if not cap:
                continue
            h = pending[k]
            i, j = a[:, 0].searchsorted([p.end, p.expiry])
            block = a[i:j]
            require(np.array_equal(block[:, 0], np.arange(p.end, p.expiry, 60)))

            def first(level, d):
                return next(
                    (
                        int(t)
                        for t, o, high, low, c, v in block
                        if v > 0 and (high >= level if d > 0 else low <= level)
                    ),
                    0,
                )

            hit = first(p.entry, p.side)
            adverse = first(p.stop, -p.side)
            end = hit + 60 if hit else p.expiry
            same(h["cap"], cap)
            require(
                int(h["hit"]) == hit
                and int(h["release"]) == end
                and not int(h["renewals"])
                and h["reason"] == ("trigger" if hit else "expired")
                and int(h["adverse"]) == (adverse if adverse < end else 0)
            )
            if not hit:
                continue
            tick = float(tape.meta[p.symbol]["tickSz"])
            price = grid(p.entry * (1 + p.side * 0.0005), tick, -p.side)
            if p.side * (a[a[:, 0].searchsorted(hit), 1] - price) > 0:
                continue
            seen.add(k)
            for rule in rules:
                e = events[rule][k]
                trace = []
                actual = replay(
                    p,
                    r,
                    tape.meta,
                    {p.symbol} if r["cohort"] == "D" else set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    trace=trace,
                    overlay=rule if rule != "reserve" else "none",
                )
                require(
                    actual == e
                    and e["entry_time"] == hit
                    and e["entry"] == price
                    and not e["missing"]
                )
                z = flows(e)
                path(dict(z, qty=1, net=z["net_r"] * z["unit"]), a, f, 1.0)
                if e["trim"]:
                    verify_cut(e, p, a, f)
                    stats["loss_halves"] += 1
                if rule == "reserve":
                    verify_clock(rule, e, p, tick, a, f)
                stats["reserves"] += check_reserves(trace, p, z, a, f)
                for stamp, left, old, new, floor, reduced, first_target in trace:
                    require(p.side * (new - old) >= 0 and p.side * (old - p.stop) >= 0)
                    require(left == (0.5 if z["first"] and stamp > z["first"] else 1.0))
                stats["marks"] += len(trace)
                stats["paths"] += 1
        require(all(set(v) == seen for v in events.values()))
        if paths_only:
            return dict(stats)
        pools = {
            (c, m): {r["key"] for r in rows if select(r, c, m)}
            for c in cases
            for m in groups
        }
        expected = 0
        for name, info in summary.items():
            case, mode, rule, _ = name.split("_")
            account(
                out,
                name,
                info,
                table,
                tape,
                {"reserve": events[rule]},
                {rule: pending},
                stats,
                pools,
            )
            if rule == "reserve" and mode in ("pooled", "first", "second"):
                expected += info["account"]["fills"]
            if (
                rule == "reserve"
                and mode in ("first", "second", "abc")
                and case in ("2024", "2025", "whole")
            ):
                for suffix in (".csv", "_occupancy.csv", "_decisions.csv"):
                    require(
                        (out / (name + suffix)).read_bytes()
                        == (
                            prior / (name.replace("_reserve_", "_prior_") + suffix)
                        ).read_bytes()
                    )
                    stats["prior_files"] += 1
        probes = loadcsv(out / "horizons.csv")
        require(len(probes) == expected * len(HORIZONS))
        for v in probes:
            same(
                v["stress"],
                float(v["gross"]) - float(v["double_cost"]) - float(v["carry"]),
            )
            r = table[v["key"]]
            a, f = tape.prices(r["period"], r["symbol"])
            t = int(v["exit_minute"])
            idx = a[:, 0].searchsorted(t)
            require(a[idx, 0] == t and a[idx, 5] > 0 and int(v["horizon"]) in HORIZONS)
        stats["probes"] = len(probes)
    return dict(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("src", "out", "prior", "report"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    result = validate(a.src, a.out, a.prior)
    with a.report.open("x") as file:
        json.dump(result, file, indent=1)
    print(result)
