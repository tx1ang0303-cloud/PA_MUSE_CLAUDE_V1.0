"""Prespecified PA25 rejection checks. No permissions, orders, or deployment switches."""

import argparse
import json
from pathlib import Path


def assess(results):
    tests = {}
    for case in ["summer", "winter", "2024", "2025", "whole"]:
        base, trial = (
            results[case + "_pooled_" + x + "_shock"] for x in ("reserve", "both")
        )
        a, b = base["sections"]["total"], trial["sections"]["total"]
        name = case + "."
        if case in ("summer", "winter"):
            tests.update(
                {
                    name + "higher_stress": b["stress"] > a["stress"],
                    name + "smaller_drawdown": trial["intraday"]["dd"]
                    < base["intraday"]["dd"],
                    name + "red_count": b["red"] <= a["red"],
                    name + "giveback": b["giveback"] <= a["giveback"],
                    name + "cost_19": min(b["extra_cost"], trial["fees"]["19"]["net"])
                    > 0,
                    name + "without_largest": trial["fees"]["14"]["excluding_best"] > 0,
                }
            )
        tests[name + "stress_positive"] = (
            min(b["stress"], trial["fees"]["14"]["net"]) > 0
        )
        tests[name + "risk"] = not (
            b["overruns"] or b["breaches"] or trial["gaps"]["0.01"]["above"]
        )
        tests[name + "capacity"] = (
            trial["above_tenth"] == 0 and trial["account"]["peak_slots"] <= 5
        )
        if case == "whole":
            for m in ["crypto", "stock"]:
                tests[name + m] = trial["sections"][m]["stress"] > 0
    return dict(
        scope="offline_only",
        checks=tests,
        failed=[k for k, v in tests.items() if not v],
        unverified=[
            "book_depth",
            "live_receipts",
            "actual_gap_loss",
            "partial_fills",
            "prospective_validation",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("accounts", type=Path)
    cli.add_argument("report", type=Path)
    a = cli.parse_args()
    doc = assess(json.loads((a.accounts / "results.json").read_text()))
    with a.report.open("x") as f:
        json.dump(doc, f, indent=1)
    print(doc["failed"])
