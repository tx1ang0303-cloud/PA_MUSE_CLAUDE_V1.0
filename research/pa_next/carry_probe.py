"""Supplementary paper experiment. Keep the precomputed weekly permissions fixed."""

import json
from functools import lru_cache

import numpy as np

from account import run
from channel import DAY
from compare import export, loadcsv
from expect_study import configuration, parse, summary
from floor_probe import readplan
from minute import FEE, walk
from swing_study import minute_slice
from verify_minute import audit


def adverse_history(rates, t, side):
    if type(t) is not int or type(side) is not int or side not in (-1, 1):
        raise ValueError("bad funding clock")
    latest = int(np.searchsorted(rates[:, 0], t))
    first = int(np.searchsorted(rates[:, 0], t - 3 * DAY))
    r = rates[first:latest]
    if (
        len(r) < 9
        or not np.isfinite(r).all()
        or r[0, 0] > t - 3 * DAY + 28800
        or r[-1, 0] < t - 28800
        or np.any(np.diff(r[:, 0]) > 28800)
        or np.any(np.diff(r[:, 0]) <= 0)
    ):
        return None
    return float(np.maximum(r[:, 1] * side, 0).sum())


def study(args):
    specs, table, cohorts = configuration(args)
    loc = {(y, s): folder for y, s, _, _, folder in table}
    folder = args.dest
    out = folder / "funding"
    out.mkdir()

    @lru_cache(maxsize=32)
    def pair(y, s):
        with np.load(loc[y, s] / (s + ".npz")) as d:
            f = d["funding"]
        return (
            np.load(loc[y, s] / (s + ".npy"), mmap_mode="r"),
            f,
            {int(t): float(v) for t, v in f},
        )

    paths = {}
    estimates = {}
    score = {}
    records = []
    for year, cohort, _ in cohorts:
        feed = [
            r for r in loadcsv(folder / (cohort + "_scored.csv")) if int(r["robust"])
        ]
        plans = [readplan(r) for r in feed]
        limits = {r["key"]: float(r["volume_cap"]) for r in feed}
        for r, p in zip(feed, plans, strict=True):
            if p.key in estimates:
                continue
            s = p.symbol
            a, f, fees = pair(year, s)
            burden = adverse_history(f, p.end, p.side)
            estimates[p.key] = burden
            allowed = burden is not None and burden <= 2 * FEE
            records.append(
                dict(
                    key=p.key,
                    signal=p.end,
                    side=p.side,
                    prior_72h=burden,
                    allowed=int(allowed),
                )
            )
            event = walk(
                p,
                float(r["partial"]),
                float(specs[s]["tickSz"]),
                minute_slice(a, p.end),
                fees,
                "swing",
                owner="system",
                order="capped",
                hours=72,
                funding_guard=True,
            )
            if event:
                event.update(
                    family=r["family"],
                    reserved=int(r["reserved"]),
                    turnover=float(a[a[:, 0].searchsorted(event["entry_time"]), 5]),
                )
            paths[p.key] = event
        for name in ("tighten", "budget"):
            label = cohort + "_" + name + "_bounded"
            candidates = [
                p
                for p in plans
                if name == "tighten"
                or (estimates[p.key] is not None and estimates[p.key] <= 2 * FEE)
            ]
            rows, d, c, n = run(
                candidates, specs, lambda p: paths[p.key], "bounded", caps=limits
            )
            for r in rows:
                r["participation"] = (
                    r["qty"]
                    * float(specs[r["symbol"]]["ctVal"])
                    * r["entry"]
                    / r["turnover"]
                )
            for suffix, items in (("", rows), ("_decisions", d), ("_changes", c)):
                export(out / (label + suffix + ".csv"), items)
            sections, failed = summary(rows, year, cohort)
            info = dict(
                account=n,
                sections=sections,
                failed=failed,
                excluded=len(plans) - len(candidates),
            )
            info["audit"] = audit(out, label, info, specs)
            score[label] = info
            t = sections["total"]
            print(
                label,
                info["excluded"],
                t["n"],
                round(t["net"], 3),
                round(t["stress"], 3),
                t["overrun"],
                t.get("stress_overrun", 0),
            )
    export(out / "adverse.csv", records)
    (out / "results.json").write_text(json.dumps(score, allow_nan=False, indent=1))


if __name__ == "__main__":
    study(parse())
