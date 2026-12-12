"""End-to-end offline report for two disjoint symbol pools with a shared five-slot budget per run."""

import argparse
import json
from pathlib import Path

import compare
import exits
import replay
import validation


def assess(rows):
    failed = []
    index = {(r["policy"], r["period"]): r for r in rows}
    for period in ("early", "later", "screened_later"):
        r = index["staged", period]
        if int(r["n"]) < 30:
            failed.append(period + "/insufficient_sample")
        elif not (float(r["net_r"]) > 0 and float(r["stress_r"]) > 0):
            failed.append(period + "/nonpositive")
    return failed


def run(cache, directory, jobs):
    here = Path(__file__).resolve().parent
    base, extra = (
        json.loads((here / f).read_text(encoding="utf8"))
        for f in ("study.json", "additional.json")
    )
    if set(base["stock"] + base["crypto"]) & set(
        extra["stock"] + extra["crypto"]
    ) or any(base[k] != extra[k] for k in ("begin", "end", "sessions")):
        raise ValueError("pools must be disjoint with matching clocks")
    directory.mkdir(parents=True, exist_ok=False)
    failures = {}
    for name, universe in (("core", base), ("extra", extra)):
        for interval in (15, 60):
            run_id = name + str(interval)
            cfg = dict(universe, signal_minutes=interval)
            out = directory / run_id
            replay.run(cache, cfg, out, jobs)
            validation.diagnose(out, cfg)
            compare.run(out, cfg, out / "allocation")
            exits.run(cache, out, cfg, out / "management")
            rows = compare.loadcsv(out / "management" / "summary.csv")
            failures[run_id] = assess(rows)
    (directory / "assessment.json").write_text(
        json.dumps(
            {"failures": failures, "research_only": True, "orders_enabled": False},
            indent=2,
        ),
        encoding="utf8",
    )
    print(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.cache, args.directory, args.jobs)
