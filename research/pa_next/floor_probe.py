"""Locked, identical-entry profit-retention diagnostic. No new signals or reinvestment."""

import json
from functools import lru_cache

import numpy as np

from compare import export, loadcsv
from expect_study import configuration, parse
from minute import walk
from structure import Plan
from swing_study import measures, minute_slice
from verify_minute import require, same


def readplan(row):
    fields = {}
    for name in Plan.__dataclass_fields__:
        x = row[name]
        if name in ("entry", "stop", "target"):
            x = float(x)
        elif name not in ("key", "market", "symbol", "setup"):
            x = int(x) if x else None
        fields[name] = x
    return Plan(**fields)


def diagnostic(args):
    specs, tables, cohorts = configuration(args)
    location = {(y, s): source for y, s, _, _, source in tables}
    dest = args.dest

    @lru_cache(maxsize=16)
    def inputs(year, s):
        cache = location[year, s]
        a = np.load(cache / (s + ".npy"), mmap_mode="r", allow_pickle=False)
        with np.load(cache / (s + ".npz"), allow_pickle=False) as z:
            return a, {int(t): float(v) for t, v in z["funding"]}

    memo = {}
    output = {}
    comparisons = []
    for year, group, _ in cohorts:
        data = {r["key"]: r for r in loadcsv(dest / (group + "_scored.csv"))}
        table = loadcsv(dest / (group + "_robust_bounded.csv"))
        probe = []
        for r in table:
            key = r["key"]
            s = r["symbol"]
            p = readplan(data[key])
            if key not in memo:
                a, f = inputs(year, s)
                memo[key] = walk(
                    p,
                    float(r["half"]),
                    float(specs[s]["tickSz"]),
                    minute_slice(a, p.end),
                    f,
                    "swing",
                    owner="system",
                    order="capped",
                    hours=72,
                    secure=True,
                )
            v = memo[key]
            require(
                v is not None
                and int(r["entry_time"]) == v["entry_time"]
                and v["exit_end"] <= int(r["exit_end"])
            )
            same(float(r["entry"]), v["entry"])
            risk = float(r["risk"])
            trade = dict(
                v, net=risk * v["net_r"], stress=risk * v["stress_r"], risk=risk
            )
            probe.append(trade)
            comparisons.append(
                dict(
                    cohort=group,
                    key=key,
                    original=float(r["net"]),
                    retained=trade["net"],
                    old_red=int(r["red"]),
                    red=trade["red"],
                    original_peak_r=float(r["peak_r"]),
                    new_peak_r=v["peak_r"],
                    original_first=int(r["first"]),
                    new_first=v["first"],
                    original_end=int(r["exit_end"]),
                    new_end=v["exit_end"],
                    reason=v["reason"],
                )
            )
        m = measures(probe)
        m["lost_winners"] = sum(
            float(r["net"]) > 0 >= v["net"] for r, v in zip(table, probe, strict=True)
        )
        m["rescued"] = sum(
            float(r["net"]) < 0 <= v["net"] for r, v in zip(table, probe, strict=True)
        )
        output[group] = m
    export(dest / "retention_pairs.csv", comparisons)
    (dest / "retention.json").write_text(json.dumps(output, indent=1, allow_nan=False))
    for k, r in output.items():
        print(
            k,
            r["n"],
            r.get("red", 0),
            round(r.get("net", 0.0), 3),
            round(r.get("stress", 0.0), 3),
        )


if __name__ == "__main__":
    diagnostic(parse())
