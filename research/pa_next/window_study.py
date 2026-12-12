"""Five-slot timing experiment. Outcomes and waiting decisions are scored separately."""

import argparse
import json
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from statistics import median

from archive import utc
from balance_study import StudyTape
from compare import export, loadcsv
from floor_probe import readplan
from legs_study import CASES as OLD
from legs_study import RULES, members, select
from liquid_study import limit, measure
from payoff_study import prepare, summary, window
from stage_verify import equity
from swing_study import weekly
from verify_minute import require, same
from window_account import run, shock_rate
from window_order import CLOCKS, outcomes, terminal

CASES = (*OLD, "2024", "back", "I26", "whole")


def season(case):
    return (
        "2024"
        if case in ("2024", "back")
        else "2025"
        if case in ("2025", "D25")
        else "2026"
    )


def population(rows, case):
    data = [r for r in rows if r["period"] == season(case)]
    if case in OLD:
        return select([r for r in data if r["cohort"] != "I"], case)
    if case == "back":
        return [r for r in data if r["cohort"] == "back"]
    if case == "I26":
        return [r for r in data if r["cohort"] == "I"]
    require(case in ("2024", "whole"))
    return data


def dates(case):
    if season(case) == "2024":
        return [utc("2024-" + md) // 1000 for md in ("09-01", "11-01", "12-28")]
    return window(case)


def sections(case, rows):
    w = dates(case)
    data = {"total": summary(rows, w[0], w[-1])}
    for m in ["crypto", "stock"] if season(case) == "2026" else ["crypto"]:
        data[m] = summary([r for r in rows if r["market"] == m], w[0], w[-1])
    for i, (x, y) in enumerate(zip(w, w[1:])):
        data[f"b{i + 1}"] = summary([r for r in rows if x <= r["signal"] < y], x, y)
    return data


def bank(rows, tape, out):
    pending = {k: {} for k in CLOCKS}
    events = {"reserve": {}, "green": {}}
    for row in rows:
        p = readplan(row)
        a, f = tape.prices(row["period"], p.symbol)
        cap = limit(a, p.end)
        same(cap, row["volume_cap"])
        if not cap:
            continue
        touch, by = outcomes(row, tape.meta, a, f)
        for mode, event in by.items():
            events[mode][p.key] = event
        for name in CLOCKS:
            pending[name][p.key] = terminal(p, name, touch, a, tape.meta[p.symbol], cap)
    (out / "events.json").write_text(json.dumps(events, allow_nan=False))
    for k, data in pending.items():
        export(
            out / (k + "_pending.csv"),
            [dict(key=i, **asdict(v)) for i, v in data.items()],
        )
    return events, pending


def delta(case, trades, baseline):
    a, b = dates(case)[0], dates(case)[-1]
    rows = trades + [
        dict(signal=e["signal"], net=-e["net"], stress=-e["stress"]) for e in baseline
    ]
    x = {e["key"]: e for e in trades}
    y = {e["key"]: e for e in baseline}
    parts = {}
    for key, keys in [
        ("added", x.keys() - y.keys()),
        ("lost", y.keys() - x.keys()),
        ("shared", x.keys() & y.keys()),
    ]:
        parts[key] = dict(
            n=len(keys),
            **{
                m: math.fsum(
                    x.get(i, {}).get(m, 0) - y.get(i, {}).get(m, 0)
                    for i in sorted(keys)
                )
                for m in ("net", "stress")
            },
        )
    return dict(
        weekly(rows, a, b),
        **parts,
        **{m: math.fsum(r[m] for r in rows) for m in ("net", "stress")},
    )


def replay_case(
    case, mode, clock, tape, items, events, pending, out, prev, *, shock=False
):
    name = "_".join((case, mode, clock)) + ("_shock" if shock else "")
    seq, caps, guards = items
    year = season(case)
    meta = tape.meta
    t, d, h, c = run(
        seq,
        meta,
        caps,
        guards,
        pending[clock],
        events["green" if mode == "green" else "reserve"],
        shock=shock,
    )
    for e in t:
        e["participation"] = (
            e["qty"] * float(meta[e["symbol"]]["ctVal"]) * e["entry"] / e["turnover"]
        )
    legs = measure(t, lambda s: tape.prices(year, s)[0], meta)
    curve, days = equity(int(year), t, meta, lambda y, s: tape.prices(str(y), s), name)
    for ext, rows in [
        ("", t),
        ("_decisions", d),
        ("_occupancy", h),
        ("_legs", legs),
        ("_daily", days),
    ]:
        file = out / (name + ext + ".csv")
        export(file, rows)
        if not shock and case in OLD and clock == "prior" and ext in ("", "_decisions"):
            require(
                file.read_bytes()
                == (prev / (case + "_" + mode + ext + ".csv")).read_bytes()
            )
    data = sections(case, t)
    v = data["total"]
    late = [e for e in t if e["entry_time"] >= e["signal"] + 900]
    volumes = dict(
        legs=len(legs),
        tenth=sum(e["share"] > 0.1 for e in legs),
        whole=sum(e["share"] > 1 for e in legs),
    )
    delays = [(e["entry_time"] - e["signal"]) // 60 for e in t]
    failed = [k for k, s in data.items() if s["fail"]]
    if volumes["tenth"]:
        failed.append("participation")
    if v["extra_cost"] <= 0:
        failed.append("extra_cost")
    info = dict(
        account=c,
        intraday=curve,
        sections=data,
        volume=volumes,
        after_first_stress_loss=sum(e["first"] > 0 and e["stress"] < 0 for e in t),
        gross=math.fsum(e["risk"] * e["gross_r"] for e in t),
        fees=math.fsum(e["risk"] * e["cost_r"] for e in t),
        funding=math.fsum(e["risk"] * e["carry_r"] for e in t),
        positive=sum(e["net"] > 0 for e in t),
        waiting_minutes=sum(
            (v["release"] - r["signal"]) // 60 for r, v in zip(d, h, strict=True)
        ),
        median_minutes=median(delays) if delays else None,
        late=dict(
            n=len(late),
            net=math.fsum(e["net"] for e in late),
            stress=math.fsum(e["stress"] for e in late),
        ),
        failures=failed + ["full_depth_unverified", "live_receipts_unverified"],
    )
    lookup = {p.key: p for p in seq}
    info["gaps"] = {}
    for gap in (0.01, 0.02):
        pct = [
            shock_rate(lookup[r["key"]], gap) * r["margin"] / r["capital"] for r in d
        ]
        info["gaps"][str(gap)] = dict(
            maximum=max(pct, default=0.0), above=sum(v > 0.0025 + 1e-10 for v in pct)
        )
    if shock:
        require(info["gaps"]["0.01"]["above"] == 0)
    return info, t


def study(src, prev, out):
    out.mkdir()
    results = {}
    rows = loadcsv(src / "plans.csv")
    with StudyTape(src) as tape:
        tape.prices = lru_cache(maxsize=None)(tape._fetch)
        events, pending = bank(rows, tape, out)
        for case in CASES:
            pool = population(rows, case)
            for mode in RULES:
                items = prepare(members(pool, mode), "floor")
                by = {}
                for clock in CLOCKS:
                    info, trades = replay_case(
                        case, mode, clock, tape, items, events, pending, out, prev
                    )
                    name = "_".join((case, mode, clock))
                    if clock != "prior":
                        info["vs_prior"] = delta(case, trades, by["prior"])
                        ref = {
                            "bar": "prior",
                            "guard": "bar",
                            "checked": "guard",
                            "cancel": "prior",
                        }[clock]
                        info["step"] = dict(base=ref, **delta(case, trades, by[ref]))
                    results[name] = info
                    by[clock] = trades
                    if case in (
                        "2024",
                        "2025",
                        "all",
                        "whole",
                        "back",
                        "H26",
                        "I26",
                    ) and clock in ("prior", "checked"):
                        stressed, new = replay_case(
                            case,
                            mode,
                            clock,
                            tape,
                            items,
                            events,
                            pending,
                            out,
                            prev,
                            shock=True,
                        )
                        stressed["vs_unsized"] = delta(case, new, trades)
                        results[name + "_shock"] = stressed
            print(
                case,
                [
                    (
                        results[case + "_abc_" + c]["account"]["fills"],
                        round(
                            results[case + "_abc_" + c]["sections"]["total"]["stress"],
                            2,
                        ),
                    )
                    for c in CLOCKS
                ],
                flush=True,
            )
    (out / "results.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "prev", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    study(a.src, a.prev, a.out)
