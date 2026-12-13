"""Frozen monthly models. Market geometry is generated separately from forward labels."""

from datetime import datetime
from hashlib import sha256

import numpy as np

from archive import TZ
from balance_study import StudyTape
from compare import export
from recent_inputs import SHIFT
from room_features import FEATURES, extract
from verify_minute import require, same


def clears(value, risk):
    # Inputs are per underlying unit. A fixed USDT epsilon misclassifies low prices.
    require(np.isfinite([value, risk]).all() and risk > 0)
    return value / risk > 1e-8


def realized(db, tape):
    rows = {}
    for k, e in db.events["runner"].items():
        a, f = tape.prices("range", e["symbol"])
        start, end = e["entry_time"], e["exit_end"]
        m = a[slice(*a[:, 0].searchsorted([start, end]))]
        require(len(m) * 60 == end - start and m[0, 0] == start and m[-1, 5] > 0)
        d = e["side"]
        traded = m[:, 5] > 0
        entry = e["entry"]
        sale = e["first"] or e["trim"]
        px = e["half"] if e["first"] else e["trim_px"]
        left = np.where(m[:, 0] >= sale, 0.5, 1.0) if sale else np.ones(len(m))
        debit = np.zeros(len(m))
        for time, rate in f[slice(*f[:, 0].searchsorted([start + 1, end]))]:
            j = int((time - start) // 60)
            require(0 < j < len(m) and m[j, 0] == time)
            debit[j] = m[j, 1] * rate * d * left[j - 1]
        carry = np.cumsum(debit)
        fee = 0.0014
        cash = (1 - left) * (d * (px - entry) - fee * px) - fee * entry - carry
        extreme = m[:, 2 if d == 1 else 3]
        best = float(
            max((cash + left * (d * (extreme - entry) - fee * extreme))[traded])
        )
        close = m[:, 4].copy()
        close[-1] = e["final_px"]
        mark = cash + left * (d * (close - entry) - fee * close)
        r = float(mark[-1] / e["unit"])
        same(r, e["net_r"] - e["cost_r"])
        rows[k] = {
            "key": k,
            "settled": end,
            "entry": start,
            "dead": int(not clears(best, e["unit"])),
            "best_r": best / e["unit"],
            "green": int(clears(max(mark), e["unit"])),
            "first": int(bool(e["first"])),
            "net_r": r,
        }
    return rows


def cutoff(t):
    if t >= SHIFT:
        return SHIFT
    return int(
        datetime.fromtimestamp(t, TZ)
        .replace(day=1, hour=0, minute=0, second=0)
        .timestamp()
    )


def matrix(rows):
    x = np.asarray([[r[v] for v in FEATURES] for r in rows], dtype=float)
    require(np.isfinite(x).all())
    return x


def score(rows, labels, limit):
    # Only primary, previously resolved controls are allowed to contribute targets.
    train = [
        r
        for r in rows
        if r["stamp"] < limit
        and r["n"] >= 15
        and 1 <= r["rank"] <= 12
        and r["key"] in labels
        and labels[r["key"]]["settled"] < limit
    ]
    keys = [r["key"] for r in train]
    require(
        len(keys) == len(set(keys))
        and all(r["stamp"] < labels[r["key"]]["settled"] for r in train)
    )
    meta = {
        "cutoff": limit,
        "count": len(train),
        "latest": max((labels[k]["settled"] for k in keys), default=0),
        "digest": sha256(chr(10).join(sorted(keys)).encode()).hexdigest(),
        "base_dead": None,
        "base_net": None,
        "threshold": None,
    }
    if len(train) < 100:
        return meta, None
    x = matrix(train)
    y = np.array(
        [[labels[k]["dead"], np.clip(labels[k]["net_r"], -2.0, 2.0)] for k in keys]
    )
    center = x.mean(0)
    scale = np.maximum(0.1, x.std(0))
    z = (x - center) / scale
    mean = y.mean(0)
    slope = np.linalg.solve(z.T @ z + len(x) / 4 * np.eye(x.shape[1]), z.T @ (y - mean))
    cut = float(np.quantile((mean + z @ slope)[:, 1], 0.8))
    meta.update(base_dead=float(mean[0]), base_net=float(mean[1]), threshold=cut)

    def predict(row):
        require(cutoff(row["stamp"]) == limit and row["n"] >= 15)
        p, net = mean + ((matrix([row])[0] - center) / scale) @ slope
        return float(np.clip(p, 0, 1)), float(net)

    return meta, predict


def decisions(rows, labels, *, training=None):
    if training is None:
        training = rows
    models = {}
    result = []
    for row in rows:
        t = cutoff(row["stamp"])
        if t not in models:
            models[t] = score(training, labels, t)
        info, predict = models[t]
        dead = net = None
        positive = quintile = 0
        if predict and row["n"] >= 15:
            dead, net = predict(row)
            positive = int(net > 0 and dead < info["base_dead"])
            quintile = int(net >= info["threshold"])
        result.append(
            dict(
                **row,
                cutoff=t,
                risk_hat=dead,
                net_hat=net,
                positive=positive,
                quintile=quintile,
            )
        )
    return result, [z[0] for z in models.values()]


def run(src, db, folder):
    with StudyTape(src) as tape:
        xs = extract(src, tape, db)
        y = realized(db, tape)
    scores, meta = decisions(xs, y)
    export(folder / "evidence.csv", scores)
    export(folder / "resolved.csv", list(y.values()))
    export(folder / "snapshots.csv", meta)
    print(len(xs), "decisions", len(y), "resolved", len(meta), "snapshots", flush=True)
