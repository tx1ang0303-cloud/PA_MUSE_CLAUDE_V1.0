"""Build a portable replay set. Store pre-trade fields separately from price paths."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from archive import HERE, utc
from breadth import Context
from calendar_study import continued, raw_set
from channel import monday
from compare import export, loadcsv
from floor_probe import readplan
from regime_study import caches, layout, locked, replay
from stage_inputs import one
from stage_rank import Record, train
from stage_study import vector
from swing_study import cash_cap
from verify_minute import require, same


def grade_e(args, extras, folder, out, *, report="e_scored.csv"):
    rows = loadcsv(args.dest / "observations.csv")
    trades = loadcsv(args.dest / "swing.csv")
    events = {r["key"]: r for r in trades}
    require(len(events) == len(trades))
    records = []
    for r in rows:
        e = events.get(r["key"])
        if e and not int(r["reserved"]):
            require(r["symbol"] not in extras)
            records.append(
                Record(
                    e["key"],
                    e["market"],
                    int(e["signal"]),
                    int(e["exit_end"]),
                    False,
                    vector(r),
                    float(e["stress_r"]),
                    int(e["missing"]),
                )
            )
    models = {}
    scores = []
    for s, spec in extras.items():
        market = {"1": "crypto", "3": "stock"}[spec["instCategory"]]
        source = (2026, s, market, True, folder, spec, True)
        for r in one(source, features_only=True)[0]:
            p = readplan(r)
            if p.end < utc("2026-02-01") // 1000:
                continue
            key = monday(p.end), market
            if key not in models:
                models[key] = train(records, *key, "swing")
            m = models[key]
            avg, se, order = m.predict(p, vector(r)) if m else (None, None, None)
            scores.append(
                dict(
                    r,
                    asof=key[0],
                    estimate=avg,
                    error=se,
                    rating=order.grade if order else 0,
                )
            )
    export(out / report, scores)
    return [r for r in scores if r["rating"]]


def build(args, history, recent, intervals, supplement, extra, out):
    out.mkdir()
    meta, hold, _, folders = caches(args)
    extras = json.loads((HERE / "cohort_e.json").read_text())
    require(len(extras) == 58 and not (set(meta) & set(extras)))
    meta.update(extras)
    folders.update({(2026, s): extra for s in extras})
    raw, src, _, _, _ = raw_set(args, intervals)
    forward = loadcsv(recent / "scores.csv")
    prices, checks = continued(forward, raw, src, supplement)
    require(all(not (r["price"] or r["turnover"]) for r in checks))
    rows = (
        locked(args)
        + [r for r in forward if int(r["rating"]) > 0]
        + grade_e(args, extras, extra, out)
    )
    require(len(rows) == len({r["key"] for r in rows}))
    ctx = {}
    for src in [history / "breadth.csv", recent / "context.csv"]:
        for b in loadcsv(src):
            clock = int(b["stamp"])
            if clock >= utc("2026-11-27") // 1000 and src.name == "breadth.csv":
                continue
            c = Context(
                **{
                    k: (v if k == "market" else int(v))
                    for k, v in b.items()
                    if k != "state"
                }
            )
            require(c.export()["state"] == (int(b["state"]) if b["state"] else None))
            ctx[(clock, c.market)] = c
    queue = []
    by_s = defaultdict(list)
    for r in sorted(rows, key=lambda r: (int(r["end"]), r["symbol"])):
        p = readplan(r)
        k = p.end, p.market
        group = "recent" if p.end >= utc("2026-11-27") // 1000 else str(r["year"])
        queue.append(
            dict(
                asdict(p),
                partial=float(r["partial"]),
                edge=float(r["edge"]),
                family=r["family"],
                reserved=int(r["reserved"]),
                volume_cap=float(r["volume_cap"]),
                period=group,
                cohort="E"
                if p.symbol in extras
                else "D"
                if p.symbol in hold
                else "prior",
                state=ctx[k].state() if k in ctx else None,
            )
        )
        by_s[group, p.symbol].append(queue[-1])
    export(out / "plans.csv", queue)
    (out / "specs.json").write_text(
        json.dumps({s: meta[s] for _, s in by_s}, indent=1, sort_keys=True)
    )
    arrays = {}
    for (group, s), plans in by_s.items():
        if group == "recent":
            a, f = prices[s]
        else:
            folder = folders[int(group), s]
            a = np.load(folder / (s + ".npy"), mmap_mode="r")
            with np.load(folder / (s + ".npz")) as z:
                f = z["funding"]
        # Clip only after resolving the fixed exit path. Never expose slice sizes to the queue.
        keep = np.zeros(len(a), dtype=bool)
        for r in plans:
            p = readplan(r)
            same(cash_cap(a, p.end), r["volume_cap"])
            event = replay(p, r, meta, hold, a, f)
            end = event["exit_end"] if event else p.expiry + 60
            i, j = a[:, 0].searchsorted([p.end - 900, end])
            require(np.array_equal(a[i:j, 0], np.arange(p.end - 900, end, 60)))
            keep[i:j] = True
        arrays[group + "_" + s] = np.array(a[keep])
        arrays[group + "_" + s + "_rates"] = f
    np.savez(out / "minutes.npz", **arrays)
    print(
        len(queue),
        "plans",
        sum(len(v) for k, v in arrays.items() if not k.endswith("_rates")),
        "minutes",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in [
        "paths",
        "history",
        "recent",
        "intervals",
        "supplement",
        "extra",
        "out",
    ]:
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    build(
        layout(a.paths), a.history, a.recent, a.intervals, a.supplement, a.extra, a.out
    )
