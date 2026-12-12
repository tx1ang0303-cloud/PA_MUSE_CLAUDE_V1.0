"""Retrospective timing diagnostic only, after inspecting D. No refit or new entries."""

import json
import math
from functools import lru_cache

import numpy as np

from compare import export, loadcsv
from final_check17 import setup
from floor_probe import readplan
from minute import walk
from stage_inputs import config, parse
from stage_study import portfolio
from stage_verify import equity
from swing_study import minute_slice
from verify_minute import require, same


def probe(args):
    target = args.confirm / "timing_probe"
    target.mkdir()
    meta, hold, items = setup(args)
    cache = {(y, s): folder for y, s, _, _, folder, _, _ in config(args) + items}
    bykey = {
        r["key"]: r
        for source in [args.dest / "observations.csv", args.confirm / "holdout.csv"]
        for r in loadcsv(source)
    }
    approved = [
        r["key"]
        for r in loadcsv(args.confirm / "decisions.csv")
        if int(r["swing_score"]) > 0
    ]
    results = {}

    @lru_cache(maxsize=24)
    def prices(y, s):
        folder = cache[y, s]
        with np.load(folder / (s + ".npz")) as z:
            f = z["funding"]
        return np.load(folder / (s + ".npy"), mmap_mode="r"), f

    for year in (2025, 2026):
        plans = [readplan(bykey[k]) for k in approved if int(bykey[k]["year"]) == year]
        caps = {p.key: float(bykey[p.key]["volume_cap"]) for p in plans}
        fixed = loadcsv(args.confirm / f"{year}_full.csv")
        paths = {}
        for p in plans:
            r = bykey[p.key]
            a, f = prices(year, p.symbol)
            e = walk(
                p,
                float(r["partial"]),
                float(meta[p.symbol]["tickSz"]),
                minute_slice(a, p.end),
                {int(t): float(v) for t, v in f},
                "swing",
                owner="system",
                order="capped",
                hours=72,
                funding_guard=True,
                premise=float(r["edge"]),
                stage_rule="minute_lock",
            )
            if e:
                e.update(
                    family=r["family"],
                    reserved=int(r["reserved"]),
                    fresh=int(p.symbol in hold),
                    turnover=float(a[a[:, 0].searchsorted(e["entry_time"]), 5]),
                )
                paths[p.key] = e
        comparisons = []
        for r in fixed:
            e = paths[r["key"]]
            same(e["entry"], r["entry"])
            require(e["entry_time"] == int(r["entry_time"]))
            risk = float(r["risk"])
            comparisons.append(
                dict(
                    key=e["key"],
                    old_peak=float(r["peak_r"]),
                    new_peak=e["peak_r"],
                    old_exit=r["reason"],
                    new_exit=e["reason"],
                    old_net=float(r["net"]),
                    new_net=e["net_r"] * risk,
                    delta=e["net_r"] * risk - float(r["net"]),
                    old_back=float(r["giveback_r"]) * risk,
                    new_back=e["giveback_r"] * risk,
                    old_updates=int(r["updates"]),
                    new_updates=e["updates"],
                )
            )
        label = f"{year}_minute"
        export(target / (label + "_matched.csv"), comparisons)
        info, rows = portfolio(
            target, year, label, plans, paths, meta, caps, "batch", "full"
        )
        info["curve"], days = equity(year, rows, meta, prices, label)
        export(target / (label + "_equity.csv"), days)
        info["matched"] = {
            k: math.fsum(r[k] for r in comparisons)
            for k in (
                "old_net",
                "new_net",
                "delta",
                "old_back",
                "new_back",
                "old_updates",
                "new_updates",
            )
        }
        info["matched"].update(
            changed=sum(abs(r["delta"]) > 1e-9 for r in comparisons),
            old_red=sum(r["old_peak"] >= 1 and r["old_net"] < 0 for r in comparisons),
            new_red=sum(r["new_peak"] >= 1 and r["new_net"] < 0 for r in comparisons),
        )
        results[label] = info
        print(label, info["matched"])
    (target / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    probe(parse(probe=True, holdout=True))
