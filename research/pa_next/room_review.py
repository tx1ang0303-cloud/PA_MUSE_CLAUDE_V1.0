"""Independently rebuild admission inputs, monthly fits and aggregate P&L."""

import hashlib
import sys
from datetime import datetime
from decimal import ROUND_FLOOR
from decimal import Decimal as D
from pathlib import Path
from statistics import median

import numpy as np

from archive import TZ
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import read
from opening_range import calendar
from opening_review import review
from opening_study import MONTHS
from pull_diagnosis import opportunity
from recent_inputs import SHIFT
from room_features import FEATURES, STYLES
from room_transfer import ORIGINS
from verify_minute import require, same


def keyed(rows):
    d = {r["key"]: r for r in rows}
    require(len(d) == len(rows))
    return d


def verify_geometry(row, p, record, days, lookup, series, tape):
    start = int(record["session"])
    i = lookup[start]
    now = series[slice(*series[:, 0].searchsorted([start, p.end]))]
    d = p.side
    check = lambda key, value: same(row[key], value)
    require(
        row["symbol"] == p.symbol
        and row["family"] == record["family"]
        and row["market"] == p.market
    )
    check("rank", record["rank"])
    check("stamp", p.end)
    check("side", d)
    check("stock", int(p.market == "stock"))
    check("trend", int(record["family"] == "continuation"))
    bar = now[-1]
    _, o, h, l, c, _ = bar
    check("body", d * (c - o) / (h - l))
    position = (c - l if d > 0 else h - c) / (h - l)
    check("location", position)
    check("swing", d * (c - now[-5, 1]) / (max(now[-5:, 2]) - min(now[-5:, 3])))
    stop = p.stop - d * 0.001 * p.entry
    capital = d * (p.entry - stop) + 0.0014 * (p.entry + stop)
    check("cost_ratio", 0.0014 * (p.entry + p.partial) / capital)
    m, _ = tape.prices("range", p.symbol)
    j = m[:, 0].searchsorted(p.end)
    last = [r for r in m[j - 10 : j] if r[5] > 0]
    g = [[r for r in last if (r[0] >= p.end - 300) == y] for y in (False, True)]
    push = int(
        all(b and d * (b[-1][4] - b[0][1]) > 0 for b in g)
        and d * (g[1][-1][4] - g[0][-1][4]) > 0
    )
    check("drive", push)
    check("push", int(push and position >= 0.75 - 1e-11))
    step = D(str(tape.meta[p.symbol]["tickSz"]))
    entry = float(
        step
        * d
        * (D(str(p.entry * (d + 0.0005))) / step).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    lim = (days[i][1] - p.end) // 900 - 1
    sample = []
    last = 0
    for a, b in days[max(0, i - 20) : i]:
        past = series[slice(*series[:, 0].searchsorted([a, b]))]
        if len(past) * 900 != b - a:
            continue
        last = b
        window = past[len(now) : -1][:lim]
        if np.min(past[:, 5]) <= 0 or len(window) < 4:
            continue
        q = window[0, 1]
        safe = d * (window[:, 3 if d > 0 else 2] * entry / q - p.stop)
        idx = np.flatnonzero(safe <= 1e-12 * entry)
        high = d * window[: idx[0] if len(idx) else len(window), 2 if d > 0 else 3]
        cover = first = False
        if len(high):
            maximum = d * high.max() * entry / q
            cover = (
                d * (maximum - entry) - 0.0019 * (maximum + entry)
                >= 0.0005 * p.entry - 1e-12 * entry
            )
            first = d * (maximum - p.partial) >= -1e-12 * entry
        sample.append((cover, first, (max(past[:, 2]) - min(past[:, 3])) / past[0, 1]))
    check("history_end", last)
    n = len(sample)
    check("n", n)
    cover = sum(t[0] for t in sample)
    first = sum(t[1] for t in sample)
    check("cover", cover)
    check("hits", first)
    check("cover_rate", cover / n if n else 0)
    check("first_rate", first / n if n else 0)
    normal = median(z[2] for z in sample) if sample else 0
    needed = (max(max(now[:, 2]), p.partial) - min(min(now[:, 3]), p.partial)) / now[
        0, 1
    ]
    check("typical", normal)
    check("desired", needed)
    check("required", needed / normal if normal else 0.0)
    check("room", int(n >= 15 and cover / n >= 2 / 3 and first / n >= 1 / 3))
    check("range", int(n >= 15 and normal >= needed))
    for key in ("room", "range"):
        check(key + "_push", int(row[key]) * int(row["push"]))


def verify_fit(xs, meta, train, targets):
    # Augment the design matrix with explicit ridge penalty rows and solve by SVD.
    out = []
    for info in meta:
        limit = int(info["cutoff"])
        batch = [r for r in xs.values() if int(r["cutoff"]) == limit]
        require(batch)
        keys = sorted(
            k
            for k, r in targets.items()
            if int(r["settled"]) < limit
            and int(train[k]["rank"]) <= 12
            and int(train[k]["n"]) >= 15
        )
        require(
            len(keys) == int(info["count"])
            and hashlib.sha256(chr(10).join(keys).encode()).hexdigest()
            == info["digest"]
        )
        same(max([0] + [int(targets[k]["settled"]) for k in keys]), info["latest"])
        if len(keys) >= 100:
            v = lambda r: np.asarray([float(r[j]) for j in FEATURES])
            design = np.vstack([v(train[k]) for k in keys])
            y = np.asarray(
                [
                    [
                        int(targets[k]["dead"]),
                        min(2, max(-2, float(targets[k]["net_r"]))),
                    ]
                    for k in keys
                ]
            )
            mean = design.mean(0)
            scale = np.maximum(design.std(0), 0.1)
            x = (design - mean) / scale
            z = np.column_stack([np.ones(len(x)), x])
            penalty = np.eye(z.shape[1])[1:] * np.sqrt(len(keys) / 4)
            coef = np.linalg.lstsq(
                np.vstack([z, penalty]),
                np.vstack([y, np.zeros((len(FEATURES), 2))]),
                rcond=None,
            )[0]
            threshold = np.percentile((z @ coef)[:, 1], 80)
            same(threshold, info["threshold"])
            same(coef[0, 0], info["base_dead"])
            same(coef[0, 1], info["base_net"])
        for r in batch:
            stamp = int(r["stamp"])
            dt = datetime.fromtimestamp(stamp, TZ)
            require(
                limit
                == (
                    SHIFT
                    if stamp >= SHIFT
                    else int(datetime(dt.year, dt.month, 1, tzinfo=TZ).timestamp())
                )
            )
            if len(keys) < 100 or int(r["n"]) < 15:
                require(
                    not r["risk_hat"]
                    and not r["net_hat"]
                    and not int(r["positive"])
                    and not int(r["quintile"])
                )
                continue
            dead, net = np.r_[1.0, (v(r) - mean) / scale] @ coef
            dead = np.clip(dead, 0, 1)
            same(dead, r["risk_hat"])
            same(net, r["net_hat"])
            same(r["positive"], int(net > 0 and dead < coef[0, 0]))
            same(r["quintile"], int(net >= threshold))
        out.append(
            {
                "cutoff": limit,
                "total": len(batch),
                "scored": sum(bool(r["net_hat"]) for r in batch),
                "count": len(keys),
                "last": info["latest"],
            }
        )
    require(
        sum(x["total"] for x in out) == len(xs)
        and len({r["cutoff"] for r in meta}) == len(meta)
    )
    return out


def audit(src, root, dest, source=None):
    from room_stats import report

    db = read(root)
    xs = keyed(loadcsv(root / "evidence.csv"))
    ys = keyed(loadcsv(root / "resolved.csv"))
    meta = loadcsv(root / "snapshots.csv")
    require(xs.keys() == db.plans.keys() and ys.keys() == db.events["runner"].keys())
    origins = MONTHS if source is None else ORIGINS
    train = xs if source is None else keyed(loadcsv(source / "evidence.csv"))
    labels = ys if source is None else keyed(loadcsv(source / "resolved.csv"))
    with StudyTape(src) as tape, np.load(src / "sessions.npz") as archive:
        bars = dict(archive)
        if source is not None:
            require(not set(bars).intersection(x["symbol"] for x in train.values()))
        days = list(calendar())
        lookup = {a: i for i, (a, b) in enumerate(days)}
        for k, r in xs.items():
            p = db.plans[k]
            verify_geometry(r, p, db.table[k], days, lookup, bars[p.symbol], tape)
            if k in ys:
                y = ys[k]
                e = db.events["runner"][k]
                # A single underlying unit with all sales, charges and funding.
                net = (e["net_r"] - e["cost_r"]) * e["unit"]
                a, f = tape.prices("range", p.symbol)
                b = a[slice(*a[:, 0].searchsorted([e["entry_time"], e["exit_end"]]))]
                sold = e["first"] or e["trim"]
                cut = e["half"] if e["first"] else e["trim_px"]
                rates = {int(t): v for t, v in f if e["entry_time"] < t < e["exit_end"]}
                held = 1.0
                cash = -e["entry"] * 0.0014
                high = 0.0
                for t, op, _, _, c, v in b:
                    cash -= held * p.side * op * rates.get(int(t), 0.0)
                    if t == sold:
                        held = 0.5
                        cash += 0.5 * (p.side * (cut - e["entry"]) - cut * 0.0014)
                    z = e["final_px"] if t + 60 == e["exit_end"] else c
                    high = max(
                        high, cash + held * (p.side * (z - e["entry"]) - 0.0014 * z)
                    )
                result = opportunity(
                    dict(e, units=1.0, fee=14, qty=1.0, net=net, peak=high), tape
                )
                same(y["settled"], e["exit_end"])
                same(y["entry"], e["entry_time"])
                same(y["net_r"], net / e["unit"])
                same(y["dead"], int(result["best_extreme"] <= 1e-8 * e["unit"]))
                same(y["best_r"], result["best_extreme"] / e["unit"])
                same(y["green"], int(high > 1e-8 * e["unit"]))
                same(y["first"], int(bool(e["first"])))
    checks = verify_fit(xs, meta, train, labels)

    def admit(p, record, label):
        return p.end >= origins[0] and (
            label == "union" or int(xs[p.key][label.removesuffix("_free")]) == 1
        )

    review(src, root, dest, variants=STYLES, admit=admit, strict=True, origins=origins)
    export(dest / "chronology.csv", checks)
    report(root, dest, xs, ys, meta, origins)
    print("geometry", len(xs), "settled", len(ys), "verified fits", len(checks))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("room_review.py INPUT RESULT DEST [TRAINING_RESULT]")
    audit(*map(Path, sys.argv[1:]))
