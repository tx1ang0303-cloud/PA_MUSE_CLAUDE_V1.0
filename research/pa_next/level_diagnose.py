"""PA41. Explain signal direction, costs, sizing and bounded holding-time effects separately."""

import json
import sys
from math import fsum
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from level_study import RULES
from verify_minute import require, same


def read(p):
    return json.loads(p.read_text())


def mean(v):
    return fsum(v) / len(v) if v else None


def horizons(name, rows):
    for family in ("double", "retest"):
        for clear in (0, 1):
            group = [
                r for r in rows if r["family"] == family and int(r["clear"]) == clear
            ]
            row = {"cohort": name, "family": family, "clear": clear, "n": len(group)}
            for h in ("15", "60"):
                values = [float(r["gross" + h]) for r in group if r["gross" + h]]
                after = [float(r["after" + h]) for r in group if r["after" + h]]
                row.update(
                    {
                        "n" + h: len(values),
                        "mean" + h: mean(values),
                        "median" + h: median(values) if values else None,
                        "net" + h: mean(after),
                        "after_win" + h: sum(x > 0 for x in after),
                    }
                )
            for k in ("gross", "fee", "funding", "net", "hour_net"):
                row[k + "_r"] = mean([float(r[k]) for r in group])
            yield row


def analyze(src):
    target = src / "analysis"
    target.mkdir()
    marks = {
        g: loadcsv(src / g / "audit/marks.csv")
        for g in ("original", "additional", "rolling", "holdout")
    }
    raw = marks["original"] + marks["additional"]
    upper = [r for r in marks["rolling"] if int(r["rank"]) <= 20]
    lower = [r for r in marks["rolling"] if int(r["rank"]) > 20]
    sets = {
        "core": raw,
        "upper": upper,
        "lower": lower,
        "expanded": raw + upper,
        "full": raw + upper + lower,
        "holdout": marks["holdout"],
    }
    require(
        {r["key"] for r in sets["full"]}.isdisjoint(r["key"] for r in sets["holdout"])
    )
    export(
        target / "direction.csv", [z for n, v in sets.items() for z in horizons(n, v)]
    )
    cases = []
    results = []
    fixed = []
    for n, v in sets.items():
        by_key = {r["key"]: r for r in v}
        require(len(v) == len(by_key))
        p = (
            src
            / ("rolling" if n in ("upper", "lower") else n)
            / ({"upper": "upper", "lower": "lower", "holdout": "late"}.get(n, "all"))
        )
        summary = read(p / "summary.json")
        gates = read(p.parent / "audit/check.json")["samples"][p.name]["gates"]
        for m in RULES:
            z = summary[m + "_14"]
            grouped = loadcsv(p / (m + "_14_trades.csv"))
            times = loadcsv(p / (m + "_14_cash.csv"))
            require(
                len(grouped) == z["n"]
                and len({r["key"] for r in grouped}) == len(grouped)
            )
            nav = high = 500.0
            for r in times:
                nav += float(r["change"])
                high = max(high, nav)
            same(nav - 500, z["net"])
            same(high, z["cash_high"])
            floor = 500 + (high - 500) / 2 if high >= 502.5 else 493.75
            require(nav >= floor - 1e-8)
            check = gates[m]
            results.append(
                dict(
                    cohort=n,
                    rule=m,
                    net7=summary[m + "_7"]["net"],
                    net19=summary[m + "_19"]["net"],
                    **{
                        k: z[k]
                        for k in (
                            "n",
                            "wins",
                            "net",
                            "worst",
                            "debit",
                            "positive_to_loss",
                            "first",
                            "first_loss",
                            "dd_cash",
                            "cash_high",
                            "back",
                            "lower",
                            "upper",
                            "excluding_best",
                        )
                    },
                    equity=z["markets"]["stock"]["n"],
                    floor=floor,
                    headroom=nav - floor,
                    too_small=z["counts"].get("below_minimum", 0),
                    peak_slots=z["counts"]["peak_slots"],
                    positive_starts=check["wins"]["14"],
                    starts=check["total"],
                    passed=check["passed"],
                )
            )
        timed = {r["key"]: r for r in loadcsv(p / "hour_14_trades.csv")}
        base = loadcsv(p / "retest_14_trades.csv")
        impacts = []
        for order in base:
            k = order["key"]
            r = by_key[k]
            require(r["family"] == "retest" and r["clear"] == "1")
            risk = float(order["risk"])
            orig = float(order["net"])
            same(orig, risk * float(r["net"]))
            counter = risk * float(r["hour_net"])
            impacts.append(counter - orig)
            if k in timed:
                same(
                    float(timed[k]["net"]),
                    float(timed[k]["risk"]) * float(r["hour_net"]),
                )
            cases.append(
                dict(
                    cohort=n,
                    **r,
                    qty=order["qty"],
                    risk=risk,
                    original=orig,
                    timed=counter,
                    delta=counter - orig,
                    actual=timed.get(k, {}).get("net", ""),
                )
            )
        old = summary["retest_14"]["net"]
        new = summary["hour_14"]["net"]
        effect = fsum(impacts)
        fixed.append(
            {
                "cohort": n,
                "n": len(base),
                "common": len({x["key"] for x in base} & timed.keys()),
                "improved": sum(v > 1e-9 for v in impacts),
                "worse": sum(v < -1e-9 for v in impacts),
                "original": old,
                "fixed": old + effect,
                "effect": effect,
                "actual": new,
                "allocation": new - old - effect,
            }
        )
    for k, v in [("cases", cases), ("accounts", results), ("fixed", fixed)]:
        export(target / (k + ".csv"), v)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
