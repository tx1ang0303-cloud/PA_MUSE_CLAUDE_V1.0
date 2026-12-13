"""Chronological group-level test on the PA-17 frozen shadow events."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from archive import utc
from breadth import POLICIES, SUPPLEMENT, contexts, limits
from channel import span
from compare import export, loadcsv
from final_check17 import setup
from floor_probe import readplan
from minute import walk
from queue_probe import paired
from safety import exposure
from stage_inputs import config
from stage_study import portfolio
from stage_verify import equity
from swing_study import minute_slice, weekly
from verify_minute import require


def layout(src):
    return SimpleNamespace(
        **{
            k: src.parent / v
            for k, v in json.loads(src.read_text(encoding="utf8")).items()
        }
    )


def caches(args):
    meta, hold, fresh = setup(args)
    rows = config(args) + fresh
    bykey = {(y, s): folder for y, s, _, _, folder, _, _ in rows}
    require(len(bykey) == len(rows))
    return meta, hold, rows, bykey


def replay(
    plan,
    r,
    meta,
    hold,
    a,
    f,
    *,
    rule="ladder",
    trace=None,
    retest=False,
    overlay="none",
    not_before=None,
    net_guard=None,
    entry_test=None,
    wait_minutes=None,
    take_bounce=False,
    trial=None,
):
    s = plan.symbol
    e = walk(
        plan,
        float(r["partial"]),
        float(meta[s]["tickSz"]),
        minute_slice(a, plan.end),
        {int(t): float(v) for t, v in f},
        "swing",
        owner="system",
        order="capped",
        hours=72,
        funding_guard=True,
        premise=float(r["edge"]),
        stage_rule=rule,
        trace=trace,
        retest=retest,
        overlay=overlay,
        not_before=not_before,
        net_guard=net_guard,
        entry_test=entry_test,
        wait_minutes=wait_minutes,
        take_bounce=take_bounce,
        trial=trial,
    )
    if e:
        e.update(
            family=r["family"],
            reserved=int(r["reserved"]),
            fresh=int(s in hold),
            turnover=float(a[a[:, 0].searchsorted(e["entry_time"]), 5]),
        )
    return e


def locked(args):
    r = {
        x["key"]: x
        for f in (args.dest / "observations.csv", args.confirm / "holdout.csv")
        for x in loadcsv(f)
    }
    return [
        r[z["key"]]
        for z in loadcsv(args.confirm / "decisions.csv")
        if int(z["swing_score"]) > 0
    ]


def contributions(rows):
    # Signal-time direction count includes other same-clock fills. No future entry is used to size a plan.
    out = []

    def key(r):
        return exposure(r["market"], r["symbol"], r["side"])

    for r in rows:
        count = sum(
            key(q) == key(r) and q["signal"] <= r["signal"] < q["exit_end"]
            for q in rows
        )
        out.append(dict(r, same=count))
    return out


def score_account(rows, raw, meta, label, year, lookup):
    checks = contributions(rows)
    curve, daily = equity(year, rows, meta, raw, label)
    days = [
        dict(
            v,
            close=float(v["close"]),
            low=float(v["low"]),
            high=float(v["high"]),
            dd=float(v["dd"]),
        )
        for v in daily
    ]
    extra = dict(
        intraday=curve,
        first_red=sum(e["first"] > 0 and e["net"] < 0 for e in rows),
        pressure_19bp=math.fsum(
            r["stress"] - r["risk"] * r["cost_r"] * 5 / 7 for r in rows
        ),
    )
    grouped = []
    for r in checks:
        m, d = exposure(r["market"], r["symbol"], r["side"])
        b = lookup.get((r["signal"], m))
        state = b.state() if b else None
        grouped.append(
            dict(
                label=label,
                key=r["key"],
                signal=r["signal"],
                market=r["market"],
                side=r["side"],
                exposure_market=m,
                exposure_side=d,
                family=r["family"],
                state=state,
                names=b.count if b else 0,
                same=r["same"],
                net=r["net"],
                stress=r["stress"],
            )
        )
    return extra, days, grouped


def run(args, out):
    out.mkdir()
    meta, hold, items, cache = caches(args)

    def raw():
        for y, s, m, held, folder, _, _ in items:
            if held or y < 2025:
                continue
            with np.load(folder / (s + ".npz")) as data:
                yield s, m, held, data["bars"]

    lookup = contexts(raw())
    export(out / "breadth.csv", [b.export() for b in lookup.values()])

    @lru_cache(maxsize=32)
    def prices(y, s):
        folder = cache[y, s]
        with np.load(folder / (s + ".npz")) as d:
            f = d["funding"]
        return np.load(folder / (s + ".npy"), mmap_mode="r"), f

    results = {}
    all_days = []
    grouped = []
    frozen = locked(args)
    for year in (2025, 2026):
        seq = []
        paths = {}
        caps = {}
        for r in frozen:
            if int(r["year"]) != year:
                continue
            p = readplan(r)
            seq.append(p)
            caps[p.key] = float(r["volume_cap"])
            events = replay(p, r, meta, hold, *prices(year, p.symbol))
            if events:
                paths[p.key] = events
        for cohort in ("full", "isolated"):
            control = []
            for mode in (*POLICIES, SUPPLEMENT):
                if cohort == "isolated" and mode not in (
                    "reference",
                    "primary",
                    SUPPLEMENT,
                ):
                    continue
                label = f"{year}_{cohort}_{mode}"
                chosen = [p for p in seq if cohort == "full" or p.symbol in hold]
                guards = limits(chosen, lookup, mode)
                info, rows = portfolio(
                    out,
                    year,
                    label,
                    chosen,
                    paths,
                    meta,
                    caps,
                    "batch",
                    cohort,
                    side_limits=guards,
                )
                if mode == "reference":
                    control = rows
                    for suffix in (".csv", "_decisions.csv"):
                        require(
                            (args.confirm / (f"{year}_{cohort}" + suffix)).read_bytes()
                            == (out / (label + suffix)).read_bytes()
                        )
                extra, days, detail = score_account(
                    rows, prices, meta, label, year, lookup
                )
                cl = [
                    dict(signal=r["signal"], net=-r["net"], stress=-r["stress"])
                    for r in control
                ]
                extra["paired"] = weekly(
                    rows + cl, utc(f"{year}-02-01") // 1000, span(year)[1]
                )
                info.update(extra)
                if cohort == "full" and mode == "neutral":
                    export(
                        out / (label + "_arrivals.csv"),
                        [
                            paired(chosen, meta, paths, caps, i, side_limits=guards)
                            for i in range(64)
                        ],
                    )
                grouped.extend(detail)
                all_days.extend(days)
                results[label] = info
    export(out / "equity.csv", all_days)
    export(out / "exposure.csv", grouped)
    (out / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("paths", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(layout(args.paths), args.out)
