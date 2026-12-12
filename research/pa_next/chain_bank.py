"""Generate all pending decisions once for both exit rules, before account decisions."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from admit import grade
from admit_verify import recompute
from balance_study import StudyTape
from compare import export, loadcsv
from edge_study import annotate, bank
from edge_verify import validate
from verify_minute import require

RULES = ("reserve", "staged")


def build(src, out, *, rules=RULES):
    out.mkdir()
    rows = loadcsv(src / "plans.csv")
    annotate(src, rows)
    eligibility = grade(src, rows)
    export(out / "grades.csv", [v.export() for v in eligibility.values()])
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        bank(rows, tape, out, rules=rules)


def audit(src, out, *, rules=RULES, all_signals=None):
    stats = validate(
        src, out, None, rules=rules, paths_only=True, all_signals=all_signals
    )
    records = {r["key"]: r for r in loadcsv(out / "grades.csv")}
    counts = Counter()
    with StudyTape(src) as tape, np.load(src / "frames.npz") as z:
        frames = dict(z)
        tape.prices = lru_cache(None)(tape._fetch)
        for r in loadcsv(src / "plans.csv"):
            y, s = r["period"], r["symbol"]
            pools = recompute(
                r, frames[y + "_" + s], tape.prices(y, s)[0], records.pop(r["key"])
            )
            counts.update(pools)
        require(not records)
    stats["pools"] = dict(sorted(counts.items()))
    return stats


if __name__ == "__main__":
    import sys

    src, out = map(Path, sys.argv[1:])
    build(src, out)
    stats = audit(src, out)
    print(stats)
    (out / "audit.json").write_text(json.dumps(stats, indent=1))
