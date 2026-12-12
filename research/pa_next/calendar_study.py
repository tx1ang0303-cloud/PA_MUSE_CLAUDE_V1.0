"""Forward calendar audit. No new fits during the reserved window and no broker operations."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from account import amounts, run
from breadth import POLICIES, SUPPLEMENT, contexts, limits
from channel import DAY, monday, period, plans
from compare import export
from december import CUT, END, JOIN, START, collect, validate
from floor_probe import readplan
from prepare import compress
from queue_probe import paired
from regime_study import caches, layout, replay
from stage_rank import Record, inputs, train
from stage_study import load, vector
from stage_verify import equity
from swing_study import cash_cap, measures
from verify_minute import audit, require, same

ASOF = monday(START)


def frozen(args):
    rows, events = load(args.dest)
    records = []
    for r in rows:
        if not int(r["reserved"]) and r["key"] in events["swing"]:
            e = events["swing"][r["key"]]
            records.append(
                Record(
                    e["key"],
                    e["market"],
                    e["signal"],
                    e["exit_end"],
                    False,
                    vector(r),
                    e["stress_r"],
                    e["missing"],
                )
            )
    return {m: train(records, ASOF, m, "swing") for m in ("stock", "crypto")}


def grade(model, p, x):
    # A fixed-window estimate for this study only. Does not manufacture a fresh Scored order.
    require(
        START <= p.end < CUT
        and model is not None
        and model.market == p.market
        and model.asof == ASOF
        and model.last_signal < ASOF - 4 * DAY
        and model.last_settlement < ASOF
    )
    z = np.r_[1.0, np.clip((np.asarray(x) - model.center) / model.scale, -3, 3)]
    avg = float(z @ model.coeff)
    se = math.sqrt(max(0.0, float(z @ model.covariance @ z)))
    require(math.isfinite(avg + se))
    return avg, se, max(0, min(200, math.floor((avg - se) * 100)))


def saved(folder, s, step, first, last):
    data = np.load(folder / f"{s}_{step}_{first}_{last}.npy", allow_pickle=False)
    validate(data, step, first, last)
    return data


def splice(folder, s, src):
    late = saved(folder, s, 900, JOIN - DAY, CUT)
    with np.load(src / (s + ".npz")) as d:
        b, f = d["bars"], d["funding"]
    require(len(b) >= 96 and np.array_equal(late[:96, 0], b[-96:, 0]))
    same_price = np.isclose(late[:96, 1:5], b[-96:, 1:5], rtol=1e-9, atol=1e-12).all(
        axis=1
    )
    same_cash = np.isclose(late[:96, 5], b[-96:, 5], rtol=1e-6, atol=0.001)
    diff = dict(
        symbol=s, price=int((~same_price).sum()), turnover=int((~same_cash).sum())
    )
    return np.r_[b, late[96:]], f, diff


def raw_set(args, intervals):
    meta, hold, items, _ = caches(args)
    source = {}
    raw = {}
    gaps = []
    for y, s, m, h, path, _, _ in items:
        if y != 2026:
            continue
        b, f, d = splice(intervals, s, path)
        gaps.append(d)
        source[s] = path
        raw[s] = (m, h, b, f)
    require(len(raw) == len(meta))
    return raw, source, meta, hold, gaps


def merged(periods):
    out = []
    for start, end in sorted(periods):
        if start >= end:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def download(folder, requests, offline):
    tasks = sorted(set(requests))
    if offline:
        for req in tasks:
            saved(folder, *req)
    else:
        collect(folder, tasks)


def prepare(args, intervals, cache, out, offline):
    out.mkdir()
    raw, src, meta, hold, gaps = raw_set(args, intervals)
    export(out / "overlap.csv", gaps)
    require(all(not (r["price"] or r["turnover"]) for r in gaps))
    lookup = contexts(
        ((s, m, h, b) for s, (m, h, b, _) in raw.items()), start=START, stop=CUT
    )
    export(out / "context.csv", [r.export() for r in lookup.values()])
    candidates = {}
    needs = set()
    for s, (m, h, b, _) in raw.items():
        group = [
            g
            for g in plans(b, s, m, meta[s], 2026, research_end=CUT)
            if g.plan.end >= START
        ]
        if not group:
            continue
        candidates[s] = group
        needs.add((s, 0, JOIN, END))
        for g in group:
            t = g.plan.end
            if t > JOIN:
                needs.add((s, 60, t - 900, t))
    print("opportunities", sum(map(len, candidates.values())), len(needs), flush=True)
    download(cache / "signals", needs, offline)
    models = frozen(args)
    rows = []
    selected = []
    windows = defaultdict(list)
    for s, group in candidates.items():
        m, h, b, f = raw[s]
        prior = np.load(src[s] / (s + ".npy"), mmap_mode="r")
        rates = np.r_[f, saved(cache / "signals", s, 0, JOIN, END)]
        require(np.diff(rates[:, 0]).min() > 0 and np.diff(rates[:, 0]).max() <= 28800)
        bars = period(b, m == "stock")[["end", "o", "h", "l", "c", "v"]].to_numpy()
        for g in group:
            p = g.plan
            t = p.end
            data = saved(cache / "signals", s, 60, t - 900, t) if t > JOIN else prior
            bound = cash_cap(data, t)
            x = (
                inputs(g, bars, rates, bound)
                if amounts(p, meta[s], 500.0, notional=bound)
                else None
            )
            avg, se, rating = grade(models[m], p, x) if x else (None, None, 0)
            rows.append(
                dict(
                    asdict(p),
                    family=g.family,
                    partial=g.partial,
                    edge=g.edge,
                    reserved=int(h),
                    volume_cap=bound,
                    asof=ASOF,
                    eligible=int(x is not None),
                    estimate=avg,
                    error=se,
                    rating=rating,
                )
            )
            if rating:
                selected.append(p)
                windows[s].append((max(JOIN, t - 900), min(END, t + 74 * 3600)))
    rows.sort(key=lambda r: (r["end"], r["symbol"]))
    export(out / "scores.csv", rows)
    price_needs = [
        (s, 60, t, u) for s, spans in windows.items() for t, u in merged(spans)
    ]
    print("passed", len(selected), "ranges", len(price_needs), flush=True)
    download(cache / "prices", price_needs, offline)
    return rows, lookup, raw, src, meta, hold


def continued(rows, raw, src, cache):
    windows = defaultdict(list)
    for r in rows:
        if int(r["rating"]) > 0:
            t = int(r["end"])
            windows[r["symbol"]].append((max(JOIN, t - 900), min(END, t + 74 * 3600)))
    checks = []
    data = {}
    for s, spans in windows.items():
        prior = np.load(src[s] / (s + ".npy"), mmap_mode="r")
        pieces = [prior[prior[:, 0].searchsorted(START - 900) :]]
        for t, u in merged(spans):
            pieces.append(saved(cache / "prices", s, 60, t, u))
        a = np.concatenate(pieces)
        require((np.diff(a[:, 0]) > 0).all())
        _, _, b, f = raw[s]
        z = compress(a)
        z = z[z[:, 0] < CUT]
        cand = b[np.searchsorted(b[:, 0], z[:, 0])]
        require(np.array_equal(z[:, 0], cand[:, 0]))
        price = int(
            (
                ~np.isclose(z[:, 1:5], cand[:, 1:5], atol=1e-10, rtol=1e-9).all(axis=1)
            ).sum()
        )
        cash = int((~np.isclose(z[:, 5], cand[:, 5], atol=0.001, rtol=1e-6)).sum())
        checks.append(dict(symbol=s, periods=len(z), price=price, turnover=cash))
        data[s] = (a, np.r_[f, saved(cache / "signals", s, 0, JOIN, END)])
    return data, checks


def window(args, intervals, cache, out, offline):
    rows, lookup, raw, src, meta, hold = prepare(args, intervals, cache, out, offline)
    prices, checks = continued(rows, raw, src, cache)
    export(out / "minutes.csv", checks)
    require(all(not (r["price"] or r["turnover"]) for r in checks))
    seq = []
    paths = {}
    caps = {}
    for r in rows:
        if not r["rating"]:
            continue
        p = readplan(r)
        seq.append(p)
        caps[p.key] = r["volume_cap"]
        a, f = prices[p.symbol]
        same(cash_cap(a, p.end), r["volume_cap"])
        event = replay(p, r, meta, hold, a, f)
        if event:
            require(event["exit_end"] <= END and not event["missing"])
            paths[p.key] = event
    results = {}
    days = []
    for policy in (*POLICIES, SUPPLEMENT):
        label = "recent_" + policy
        trades, orders, swaps, counts = run(
            seq,
            meta,
            lambda p: paths.get(p.key),
            "batch",
            caps=caps,
            side_limits=limits(seq, lookup, policy),
        )
        require(not swaps)
        for r in trades:
            r["participation"] = (
                r["qty"]
                * float(meta[r["symbol"]]["ctVal"])
                * r["entry"]
                / r["turnover"]
            )
        export(out / (label + ".csv"), trades)
        export(out / (label + "_decisions.csv"), orders)
        sections = {}
        failed = ["unverified_depth"]
        for market in ("total", "crypto", "stock", "D"):
            g = [
                e
                for e in trades
                if market == "total"
                or market == e["market"]
                or (market == "D" and e["fresh"])
            ]
            d = measures(g) if g else dict(n=0, net=0.0, stress=0.0)
            d.update(
                breached=sum(
                    e["floor_r"] is not None and e["stress_r"] < e["floor_r"] - 1e-9
                    for e in g
                ),
                above_tenth=sum(e["participation"] > 0.1 for e in g),
                over_volume=sum(e["participation"] > 1 for e in g),
            )
            if (
                d["n"] < 30
                or min(d["net"], d["stress"]) <= 0
                or any(
                    d.get(k)
                    for k in (
                        "missing",
                        "overrun",
                        "stress_overrun",
                        "over_volume",
                        "breached",
                    )
                )
            ):
                failed.append(market)
            sections[market] = d
        info = dict(account=counts, sections=sections, failed=failed)
        info["audit"] = audit(out, label, info, meta)
        curve, daily = equity(2026, trades, meta, lambda y, s: prices[s], label)
        days.extend([d for d in daily if d["day"] >= START])
        info["intraday"] = curve
        if policy == "neutral":
            guards = limits(seq, lookup, policy)
            export(
                out / (label + "_arrivals.csv"),
                [
                    paired(seq, meta, paths, caps, i, side_limits=guards)
                    for i in range(64)
                ],
            )
        results[label] = info
        print(
            label,
            counts["fills"],
            round(curve["net"], 4),
            round(sections["total"]["stress"], 4),
            flush=True,
        )
    export(out / "equity.csv", days)
    (out / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("paths", "intervals", "cache", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--offline", action="store_true")
    flags = cli.parse_args()
    window(layout(flags.paths), flags.intervals, flags.cache, flags.out, flags.offline)
