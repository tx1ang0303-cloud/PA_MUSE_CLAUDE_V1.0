"""Rebuild PA features and matched trade paths from minute caches. No private APIs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from account import amounts
from archive import HERE
from channel import period, plans
from compare import export
from expect_study import configuration
from minute import walk
from stage_rank import FEATURES, inputs
from swing_study import cash_cap, history, minute_slice


def config(args):
    specs, tables, _ = configuration(args)
    fresh = json.loads((HERE / "untouched.json").read_text())
    if set(specs) & set(fresh) or len(fresh) != 48:
        raise ValueError("overlapping instruments")
    for s, r in fresh.items():
        market = {"1": "crypto", "3": "stock"}[r["instCategory"]]
        if market == "crypto":
            tables.append((2025, s, market, True, args.fresh25))
        tables.append((2026, s, market, True, args.fresh26))
    specs.update(fresh)
    return [
        (year, s, m, held, folder, specs[s], s in fresh)
        for year, s, m, held, folder in tables
    ]


def one(item, *, features_only=False):
    year, s, m, held, source, spec, fresh = item
    a, b, fees = history(source, s)
    rates = np.array(list(fees.items()))
    signals = plans(b, s, m, spec, year)
    period_bars = period(b, m == "stock")[["end", "o", "h", "l", "c", "v"]].to_numpy()
    observations = []
    reference = []
    staged = []
    for g in signals:
        p = g.plan
        bound = cash_cap(a, p.end)
        if not amounts(p, spec, 500.0, notional=bound):
            continue
        x = inputs(g, period_bars, rates, bound)
        if x is None:
            continue
        observations.append(
            dict(
                asdict(p),
                year=year,
                reserved=int(held),
                fresh=int(fresh),
                volume_cap=bound,
                partial=g.partial,
                edge=g.edge,
                top=g.top,
                bottom=g.bottom,
                family=g.family,
                **{"pa_" + k: v for k, v in zip(FEATURES, x, strict=True)},
            )
        )
        if features_only:
            continue
        for target, premise in ((reference, None), (staged, g.edge)):
            result = walk(
                p,
                g.partial,
                float(spec["tickSz"]),
                minute_slice(a, p.end),
                fees,
                "swing",
                owner="system",
                order="capped",
                hours=72,
                funding_guard=True,
                premise=premise,
            )
            if result:
                result.update(
                    family=g.family,
                    reserved=int(held),
                    fresh=int(fresh),
                    turnover=float(a[a[:, 0].searchsorted(result["entry_time"]), 5]),
                )
                target.append(result)
    if [r["key"] for r in reference] != [r["key"] for r in staged]:
        raise AssertionError("mismatched entries")
    return (
        observations,
        reference,
        staged,
        dict(
            year=year,
            symbol=s,
            market=m,
            reserved=int(held),
            fresh=int(fresh),
            signals=len(signals),
            scored=len(observations),
            executed=len(staged),
        ),
    )


def build(args):
    args.dest.mkdir()
    items = config(args)
    obs, ref, test, stats = [], [], [], []
    with ProcessPoolExecutor(4) as pool:
        for i, (o, r, t, k) in enumerate(pool.map(one, items)):
            obs.extend(o)
            ref.extend(r)
            test.extend(t)
            stats.append(k)
            if i % 40 == 0:
                print(i, len(items), len(obs), flush=True)
    if len(obs) != len({r["key"] for r in obs}):
        raise ValueError("duplicate candidate")
    obs.sort(key=lambda r: (r["end"], r["symbol"]))
    export(args.dest / "universe.csv", stats)
    export(args.dest / "observations.csv", obs)
    export(args.dest / "swing.csv", ref)
    export(args.dest / "staged.csv", test)
    print("complete", len(obs), len(test))


def parse(*, probe=False, holdout=False):
    parser = argparse.ArgumentParser()
    for name in (
        "fit",
        "earlier",
        "base",
        "extra",
        "reserved",
        "repeat25",
        "repeat26",
        "fresh25",
        "fresh26",
        "dest",
    ):
        parser.add_argument(name, type=Path)
    if probe:
        parser.add_argument("study", type=Path)
        parser.add_argument("output", type=Path)
    if holdout:
        for name in ("hold25", "hold26", "confirm"):
            parser.add_argument(name, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    build(parse())
