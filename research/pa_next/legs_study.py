"""Predeclared PA23 accounts. No fitted parameters or shared capital across scenarios."""

import argparse
import json
import math
from pathlib import Path

from account import run
from balance_queue import decompose
from balance_study import StudyTape
from compare import export, loadcsv
from legs_inputs import paths
from liquid_study import Delay, limit, measure
from payoff_study import groups, permutations, prepare, window
from retention_verify import check_arrivals
from stage_verify import equity
from swing_study import weekly
from verify_minute import audit, require, same

CASES = ("2025", "all", "D25", "D26", "E26", "F26", "G26", "H26", "expanded")
RULES = ("first", "second", "abc", "green")


def select(rows, case):
    yr = "2025" if case in ("2025", "D25") else "2026"
    return [
        r
        for r in rows
        if r["period"] == yr
        and (
            case == "expanded"
            or (case in ("2025", "all") and r["cohort"] != "H")
            or (len(case) == 3 and r["cohort"] == case[0])
        )
    ]


def members(rows, mode):
    return [
        r
        for r in rows
        if float(r["volume_cap"]) > 0
        and (r["family"] == mode if mode in ("first", "second") else int(r["abc"]))
    ]


def events(rows, tape):
    bank = {"reserve": {}, "green": {}}
    for r in rows:
        a, f = tape.prices(r["period"], r["symbol"])
        cap = limit(a, int(r["end"]))
        same(cap, r["volume_cap"])
        if not cap:
            continue
        for rule, e in paths(r, tape.meta, a, f):
            if e:
                bank[rule][r["key"]] = e
    require(
        set(bank["green"])
        == {r["key"] for r in rows if int(r["abc"]) and r["key"] in bank["reserve"]}
    )
    return bank


def account(out, case, mode, tape, rows, bank):
    data = members(rows, mode)
    label = case + "_" + mode
    seq, caps, guards = prepare(data, "floor")
    require(len(seq) == len(data))
    meta = tape.meta
    lookup = {r["key"]: r for r in data}
    year = "2025" if case in ("2025", "D25") else "2026"

    def prices(s):
        return tape.prices(year, s)[0]

    bank_key = "green" if mode == "green" else "reserve"
    ledger = bank[bank_key]
    actual, d, swaps, c = run(
        seq, meta, lambda p: ledger.get(p.key), "batch", caps=caps, side_limits=guards
    )
    require(not swaps)
    for e in actual:
        e["participation"] = (
            e["qty"] * float(meta[e["symbol"]]["ctVal"]) * e["entry"] / e["turnover"]
        )
    legs = measure(actual, prices, meta)
    curve, days = equity(
        int(year), actual, meta, lambda y, s: tape.prices(str(y), s), label
    )
    for ext, items in [
        ("", actual),
        ("_decisions", d),
        ("_legs", legs),
        ("_daily", days),
    ]:
        export(out / (label + ext + ".csv"), items)
    stats = groups(case, actual)
    info = dict(
        account=c,
        intraday=curve,
        sections=stats,
        gross=math.fsum(e["risk"] * e["gross_r"] for e in actual),
        fees=math.fsum(e["risk"] * e["cost_r"] for e in actual),
        carry=math.fsum(e["risk"] * e["carry_r"] for e in actual),
        positive=sum(e["net"] > 0 for e in actual),
        volume=dict(
            legs=len(legs),
            tenth=sum(e["share"] > 0.1 for e in legs),
            whole=sum(e["share"] > 1 for e in legs),
        ),
        after_first_stress_loss=sum(e["first"] > 0 and e["stress"] < 0 for e in actual),
    )
    info["audit"] = audit(out, label, info, meta)
    failed = [k for k, v in stats.items() if v["fail"]]
    if info["volume"]["tenth"]:
        failed.append("participation")
    if stats["total"]["extra_cost"] <= 0:
        failed.append("extra_cost")
    if case in ("2025", "all") and mode == "abc":
        arrival = permutations(
            out, label, seq, meta, ledger, caps, guards, Delay(seq, prices)
        )
        parts = decompose(out, label, seq, ledger)
        info.update(arrivals=arrival, attribution=parts)
        check_arrivals(out, label, info, lookup, tape, set(caps))
        if (
            parts["unique"] < 30
            or min(
                parts["confirmed_net"],
                parts["confirmed_stress"],
                arrival["median_net"],
                arrival["median_stress"],
                arrival["delay_net"],
                arrival["delay_stress"],
            )
            <= 0
        ):
            failed.append("replacement")
    else:
        failed.append("replacement_not_retested")
    info["failures"] = failed + ["full_depth_unverified"]
    return info, actual


def paired(case, x, y):
    w = window(case)
    delta = x + [
        dict(signal=r["signal"], net=-r["net"], stress=-r["stress"]) for r in y
    ]
    return dict(
        weekly(delta, w[0], w[-1]),
        net=math.fsum(r["net"] for r in delta),
        stress=math.fsum(r["stress"] for r in delta),
    )


def study(src, out):
    out.mkdir()
    rows = loadcsv(src / "plans.csv")
    summary = {}
    with StudyTape(src) as tape:
        bank = events(rows, tape)
        (out / "events.json").write_text(json.dumps(bank, allow_nan=False))
        for case in CASES:
            pool = select(rows, case)
            trades = {}
            for mode in RULES:
                info, actual = account(out, case, mode, tape, pool, bank)
                trades[mode] = actual
                if mode != "first":
                    prev = RULES[RULES.index(mode) - 1]
                    info["comparison"] = dict(
                        reference=prev, **paired(case, actual, trades[prev])
                    )
                if mode == "green":
                    fixed = [
                        dict(
                            signal=e["signal"],
                            net=e["risk"] * bank["green"][e["key"]]["net_r"],
                            stress=e["risk"] * bank["green"][e["key"]]["stress_r"],
                        )
                        for e in trades["abc"]
                    ]
                    info["same_size"] = paired(case, fixed, trades["abc"])
                summary[case + "_" + mode] = info
            print(
                case,
                [
                    (len(t), round(sum(e["stress"] for e in t), 2))
                    for t in trades.values()
                ],
                flush=True,
            )
    (out / "results.json").write_text(json.dumps(summary, allow_nan=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    study(a.inputs, a.out)
