"""Independently check confirmation ordering, liquidity, execution and queue receipts."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from balance_gate import METHODS
from balance_study import CASES, StudyTape, member
from balance_verify import compare_swaps
from compare import loadcsv
from floor_probe import readplan
from liquid_study import policies
from regime_study import replay
from retention_verify import check_reserves, verify_clock
from stage_verify import path
from verify_minute import audit, require, same


def prior_limit(a, t):
    i, j = np.searchsorted(a[:, 0], [t - 900, t])
    vol = sorted(a[i:j, 5])
    require(j - i == 15 and all(a[k, 0] == t - 60 * (j - k) for k in range(i, j)))
    if vol[3] <= 0 or a[j - 1, 5] <= 0:
        return 0.0
    return 0.1 * vol[1]


def first_passive(a, p, half, tick):
    # Alternative signed vector formulation. Only rows before the entry deadline.
    stamps, opens, h, l, closes, vol = a[
        (a[:, 0] >= p.end) & (a[:, 0] < p.expiry) & (a[:, 5] > 0)
    ].T
    d = p.side
    fav = d * (h if d > 0 else l)
    against = d * (l if d > 0 else h)
    trigger = np.flatnonzero(fav >= d * p.entry)
    if not len(trigger):
        return None
    i = trigger[0]
    if (
        min(
            d * (closes[i] - p.entry),
            d * (closes[i] - (h[i] + l[i]) / 2),
            against[i] - d * p.stop,
            d * half - fav[i],
        )
        <= 0
    ):
        return None
    hits = np.flatnonzero(against[i + 1 :] <= d * p.entry - tick * (1 - 1e-8))
    if not len(hits):
        return None
    k = i + 1 + hits[0]
    if np.any(fav[i + 1 : k] >= d * half) or d * opens[k] >= d * half:
        return None
    return int(stamps[k])


def paths(src, out, plans, tape, bank):
    count = Counter()
    require(len(plans) == len(bank["caps"]) == 2337)
    for k, r in plans.items():
        a, f = tape.prices(r["period"], r["symbol"])
        p = readplan(r)
        tick = float(tape.meta[p.symbol]["tickSz"])
        same(bank["caps"][k], prior_limit(a, p.end))
        require(0 <= bank["caps"][k] <= float(r["volume_cap"]))
        stamp = first_passive(a, p, float(r["partial"]), tick)
        require(stamp == bank["pullback"].get(k, {}).get("entry_time"))
        for name in ("prior", "pullback"):
            trace = []
            e = replay(
                p,
                r,
                tape.meta,
                {p.symbol} if r["cohort"] == "D" else set(),
                a,
                f,
                rule="reserve",
                retest=(name == "pullback"),
                trace=trace,
            )
            require(e == bank[name].get(k))
            if not e:
                continue
            require(
                e["side"] * (e["stop"] - e["initial_stop"]) >= 0 and e["missing"] == 0
            )
            if name == "pullback":
                same(e["entry"], p.entry)
                require(p.end < e["entry_time"] < p.expiry)
            path(dict(e, qty=1.0, net=e["unit"] * e["net_r"]), a, f, 1.0)
            verify_clock("reserve", e, p, tick, a, f)
            count["reserve_checks"] += check_reserves(trace, p, e, a, f)
            count[name] += 1
    return count


def ledger(prior, out, label, v, plans, tape, bank, counts):
    case, method, policy = label.split("_")
    lower = policy in ("both", "tail")
    events = bank["pullback" if policy in ("both", "pullback") else "prior"]
    eligible = {
        k
        for k, r in plans.items()
        if int(r[method]) and member(r, case) and (not lower or bank["caps"][k] > 0)
    }
    if policy == "prior":
        for ext in (".csv", "_decisions.csv"):
            require(
                (prior / (case + "_" + method + ext)).read_bytes()
                == (out / (label + ext)).read_bytes()
            )
            counts["controls"] += 1
    require(v["audit"] == audit(out, label, v, tape.meta))
    trades = loadcsv(out / (label + ".csv"))
    orders = loadcsv(out / (label + "_decisions.csv"))
    legs = loadcsv(out / (label + "_legs.csv"))
    stats = v["sections"]["total"]
    for r in orders:
        k = r["key"]
        require(k in eligible and int(r["filled"]) == (k in events))
        cap = bank["caps"][k] if lower else float(plans[k]["volume_cap"])
        require(float(r["margin"]) <= cap + 1e-8)
    expected = {}
    for r in trades:
        k = r["key"]
        e = events[k]
        for f in (
            "entry_time",
            "exit_end",
            "entry",
            "net_r",
            "stress_r",
            "first",
            "red",
            "peak_r",
        ):
            same(r[f], e[f])
        expected[k, "entry"] = (e["entry_time"], e["entry"], float(r["qty"]))
        qty = float(r["qty"])
        if e["first"]:
            qty /= 2
            expected[k, "first"] = (e["first"], e["half"], qty)
        expected[k, "exit"] = (e["exit_end"] - 60, e["final_px"], qty)
    require(len(expected) == len(legs))
    for x in legs:
        k = x["key"]
        p = plans[k]
        t, px, q = expected.pop((k, x["leg"]))
        same(t, x["time"])
        same(px, x["price"])
        same(q, x["qty"])
        a = tape.prices(p["period"], p["symbol"])[0]
        i = a[:, 0].searchsorted(t)
        same(a[i, 0], t)
        same(a[i, 5], x["turnover"])
        ct = float(tape.meta[p["symbol"]]["ctVal"])
        same(x["share"], px * q * ct / a[i, 5])
    for stage, summary in v["volume"].items():
        values = [
            float(x["share"]) for x in legs if stage == "any" or stage == x["leg"]
        ]
        require(
            len(values) == summary["n"]
            and sum(q > 0.1 for q in values) == summary["tenth"]
            and sum(q > 1 for q in values) == summary["whole"]
        )
        same(summary["peak"], max(values, default=0.0))
    for key in ("net", "stress", "red", "risk"):
        same(stats[key], math.fsum(float(r[key]) for r in trades))
    same(
        stats["first_red"],
        sum(int(r["first"]) > 0 and float(r["net"]) < 0 for r in trades),
    )
    same(
        stats["breaches"],
        sum(
            bool(r["floor_r"]) and float(r["stress_r"]) < float(r["floor_r"]) - 1e-9
            for r in trades
        ),
    )
    daily = loadcsv(out / (label + "_daily.csv"))
    same(v["intraday"]["dd"], max(float(q["dd"]) for q in daily))
    if lower and method == "base":
        counts["receipts"] += compare_swaps(
            out, label, v, plans, tape, eligible, events
        )
        counts["seeds"] += 64
        for r in loadcsv(out / (label + "_receipts.csv")):
            if r["outcome"] == "confirmed":
                p = plans[r["new"]]
                a = tape.prices(p["period"], p["symbol"])[0]
                require(
                    float(r["margin"])
                    <= min(prior_limit(a, int(r["ack"])), bank["caps"][p["key"]]) + 1e-8
                )
    counts["accounts"] += 1
    counts["orders"] += len(orders)
    counts["trades"] += len(trades)
    counts["legs"] += len(legs)


def verify(src, prior, out):
    z = json.loads((out / "results.json").read_text())
    require(
        set(z)
        == {"_".join((c, m, p)) for c in CASES for m in METHODS for p in policies(m)}
    )
    plans = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    bank = {
        k: json.loads((out / (k + ".json")).read_text())
        for k in ("prior", "pullback", "caps")
    }
    with StudyTape(src) as tape:
        counts = paths(src, out, plans, tape, bank)
        for label, v in z.items():
            ledger(prior, out, label, v, plans, tape, bank, counts)
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ["src", "prior", "out", "report"]:
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    result = verify(a.src, a.prior, a.out)
    with a.report.open("x") as f:
        json.dump(result, f, indent=1)
    print(result)
