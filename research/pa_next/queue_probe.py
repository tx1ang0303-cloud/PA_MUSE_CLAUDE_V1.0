"""Replay frozen strict admissions with and without paper replacements."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from account import run
from archive import HERE, utc
from channel import span
from compare import export, loadcsv
from expect_study import summary
from floor_probe import readplan
from swing_study import weekly
from verify_minute import audit, require


def decode(row):
    def parse(k, v):
        if k in ("key", "symbol", "market", "setup", "reason", "family"):
            return v
        if k in (
            "side",
            "signal",
            "entry_time",
            "first",
            "exit_end",
            "updates",
            "ambiguous",
            "missing",
            "zero",
            "red",
            "overrun",
            "stress_overrun",
            "reserved",
        ):
            return int(v)
        return float(v)

    return {k: parse(k, v) for k, v in row.items()}


def arrivals(plans, seed):
    def key(p):
        h = hashlib.sha256(f"{seed}/{p.key}".encode()).digest()
        return p.end, h

    return sorted(plans, key=key)


def paired(plans, specs, paths, caps, seed, *, side_limits=None):
    seq = arrivals(plans, seed)
    result = {"seed": seed}
    for mode in ("fifo", "bounded"):
        rows, _, swaps, n = run(
            seq,
            specs,
            lambda p: paths.get(p.key),
            mode,
            caps=caps,
            input_order=True,
            side_limits=side_limits,
        )
        require(n["peak_slots"] <= 5 and len(seq) == n["plans"])
        require(
            all(
                c["strong"] > c["weak"]
                and c["new_risk"] <= c["old_risk"]
                and c["new_margin"] <= c["old_margin"]
                for c in swaps
            )
        )
        result[mode + "_n"] = len(rows)
        result[mode + "_swaps"] = len(swaps)
        for field in ("net", "stress"):
            result[mode + "_" + field] = math.fsum(r[field] for r in rows)
    for field in ("net", "stress"):
        result["delta_" + field] = result["bounded_" + field] - result["fifo_" + field]
    return result


def study(folder, out):
    out.mkdir()
    specs = {}
    for name in ("products", "confirmation", "reserved", "replication"):
        extra = json.loads((HERE / (name + ".json")).read_text())
        require(not set(extra) & set(specs))
        specs.update(extra)
    trades = loadcsv(folder / "shadow.csv")
    paths = {r["key"]: decode(r) for r in trades}
    require(len(paths) == len(trades))
    results = {}
    for year, group in [(2025, "full25"), (2026, "full26")]:
        scored = loadcsv(folder / (group + "_scored.csv"))
        accepted = [readplan(r) for r in scored if int(r["robust"])]
        caps = {r["key"]: float(r["volume_cap"]) for r in scored}
        start = utc(f"{year}-02-01") // 1000
        stop = span(year)[1]
        negative_reference = []
        for mode in ("fifo", "batch", "bounded"):
            label = group + "_" + mode
            rows, decisions, changes, counts = run(
                accepted, specs, lambda p: paths.get(p.key), mode, caps=caps
            )
            for r in rows:
                r["participation"] = (
                    r["qty"]
                    * float(specs[r["symbol"]]["ctVal"])
                    * r["entry"]
                    / r["turnover"]
                )
            for suffix, items in (
                ("", rows),
                ("_decisions", decisions),
                ("_changes", changes),
            ):
                file = label + suffix + ".csv"
                export(out / file, items)
                if mode == "bounded":
                    original = folder / (group + "_robust_bounded" + suffix + ".csv")
                    require((out / file).read_bytes() == original.read_bytes())
            sections, failed = summary(rows, year, group)
            info = {"account": counts, "sections": sections, "failed": failed}
            info["audit"] = audit(out, label, info, specs)
            info["blocks"] = weekly(rows, start, stop)
            if mode == "fifo":
                negative_reference = [
                    {"signal": r["signal"], "net": -r["net"], "stress": -r["stress"]}
                    for r in rows
                ]
            else:
                info["paired_vs_fifo"] = weekly(rows + negative_reference, start, stop)
            results[label] = info
            print(
                label,
                counts["swaps"],
                len(rows),
                round(sections["total"]["net"], 3),
                round(sections["total"]["stress"], 3),
                info.get("paired_vs_fifo"),
            )
        sample = [paired(accepted, specs, paths, caps, i) for i in range(64)]
        export(out / (group + "_arrivals.csv"), sample)
    (out / "queue.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    study(args.folder, args.out)
