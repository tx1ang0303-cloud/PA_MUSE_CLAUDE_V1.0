"""Completed-session structure and paired outcome forecasts. No position or exchange access."""

import itertools
from decimal import Decimal as D
from hashlib import sha256

import numpy as np

from opening_range import calendar
from room_features import FEATURES
from room_forecast import cutoff
from verify_minute import require

FIELDS = (
    *FEATURES,
    "prev_body",
    "prev_position",
    "gap",
    "up",
    "down",
    "escape",
    "reclaim",
    "blocked",
    "follow",
)
VARIANTS = (
    "union",
    "sync",
    "context",
    "clean",
    "hold_only",
    "forecast",
    "selective",
    "positive_sync",
)


def pushes(extremes, closes):
    """A new intraday record following a distinct, non-extending counter close."""
    if not extremes or len(extremes) != len(closes):
        raise ValueError("missing extrema")
    high = extremes[0]
    pause = False
    n = 1
    for j in range(1, len(closes)):
        if extremes[j] > high:
            n += int(pause)
            high = extremes[j]
            pause = False
        elif closes[j] < closes[j - 1]:
            pause = True
    return n


def firm(o, h, l, c):
    return h > l and 2 * (c - o) >= h - l and 4 * (h - c) <= h - l


def signed(raw, d):
    for _, o, h, l, c, v in raw:
        if v > 0:
            a, b = sorted((d * D(str(h)), d * D(str(l))))
            yield d * D(str(o)), b, a, d * D(str(c))


def validate(raw, start, end):
    if (
        raw.ndim != 2
        or raw.shape[1] != 6
        or not len(raw)
        or start % 900
        or end % 900
        or not np.array_equal(raw[:, 0], np.arange(start, end, 900))
        or not np.isfinite(raw).all()
    ):
        raise ValueError("unclosed or missing session")
    _, o, h, l, c, v = raw.T
    if not (
        (l > 0) & (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h) & (v >= 0)
    ).all():
        raise ValueError("invalid quotes")


def describe(p, previous, today, clock, *, owner):
    a, b, start = clock
    d = p.side
    if (
        owner != "system"
        or not p.gate
        or d not in (-1, 1)
        or not a < b <= start < p.end
        or b - a not in (12600, 23400)
        or not 5 <= len(today) <= 16
        or (today[:, 5] <= 0).any()
        or d * (p.partial - p.entry) <= 0
    ):
        raise ValueError("not a system opening")
    validate(today, start, p.end)
    validate(previous, a, b)
    prior = list(signed(previous, d))
    bars = list(signed(today, d))
    end = bars[-1][-1]
    hi, lo, cl = ([r[j] for r in bars] for j in (1, 2, 3))
    up = pushes(hi, cl)
    down = pushes([-x for x in lo], [-x for x in cl])
    tail = bars[-6:]
    follow = any(
        firm(*x) and firm(*y) and y[-1] > x[-1] for x, y in itertools.pairwise(tail)
    )
    strong = blocked = escape = reclaim = valid = False
    body = position = gap = 0.0
    if prior:
        high = max(x[1] for x in prior)
        low = min(x[2] for x in prior)
        o, c = prior[0][0], prior[-1][3]
        valid = high > low
        if valid:
            width = high - low
            body, position = float((c - o) / width), float((c - low) / width)
            gap = float((bars[0][0] - c) / width)
            strong = firm(o, high, low, c)
            escape = end > high
            reclaim = min(lo) <= low < end
            blocked = any(
                d * D(str(p.entry)) < v < d * D(str(p.partial)) for v in (high, low)
            )
    clean = valid and not blocked and up < 3
    trend = p.setup != "range_failure"
    hold = clean and (
        (end > bars[0][0] and (strong or follow))
        if trend
        else (down >= 2 and (reclaim or follow))
    )
    return {
        "yesterday": a,
        "previous_end": b,
        "session": start,
        "bars": len(bars),
        "valid": int(valid),
        "strong_prior": int(strong),
        "prev_body": body,
        "prev_position": position,
        "gap": gap,
        "up": up,
        "down": down,
        "escape": int(escape),
        "reclaim": int(reclaim),
        "blocked": int(blocked),
        "follow": int(follow),
        "clean": int(clean),
        "hold": int(hold),
    }


def context_rows(src, db, evidence):
    dates = list(calendar())
    lookup = {v[0]: (*dates[i - 1], v[0]) for i, v in enumerate(dates) if i}
    require(set(db.plans) == set(evidence))
    with np.load(src / "sessions.npz") as z:
        bars = dict(z)
    records = []
    for k, p in db.plans.items():
        r = evidence[k]
        require(
            (r["symbol"], int(r["stamp"]), int(r["side"])) == (p.symbol, p.end, p.side)
        )
        clock = lookup[int(db.table[k]["session"])]
        a = bars[p.symbol]
        i, j, h, l = a[:, 0].searchsorted([*clock, p.end])
        x = describe(p, a[i:j], a[h:l], clock, owner="system")
        records.append(
            {
                "key": k,
                "stamp": p.end,
                "symbol": p.symbol,
                "market": p.market,
                "family": r["family"],
                "rank": int(r["rank"]),
                "n": int(r["n"]),
                "positive": int(r["positive"]),
                **{v: float(r[v]) for v in FEATURES},
                **x,
            }
        )
    return records


def stressed(e):
    # Only actual stop executions and protective half executions carry the extra cost.
    px = (
        e["final_px"] * (0.5 if e["first"] or e["trim"] else 1.0)
        if e["reason"] in ("stop", "gap_stop", "crossed_guard")
        else 0.0
    )
    if e.get("slice_time"):
        px += e["slice_px"] / 2
    return e["net_r"] - e["cost_r"] * 12 / 7 - 0.0005 * px / e["unit"]


def outcomes(book):
    control = book["union"]
    half = book["slice_sync"]
    require(control.keys() == half.keys())
    result = {}
    for k, x in control.items():
        y = half[k]
        require(
            y["exit_end"] <= x["exit_end"]
            and x["entry"] == y["entry"]
            and x["entry_time"] == y["entry_time"]
        )
        result[k] = {
            "settled": max(x["exit_end"], y["exit_end"]),
            "ordinary": stressed(x),
            "protected": stressed(y),
        }
    return result


def vector(r):
    return [min(r[f], 3) if f in ("up", "down") else r[f] for f in FIELDS]


def fit(original, labels, t):
    rows = [
        x
        for x in original
        if x["stamp"] < t
        and x["rank"] <= 12
        and x["valid"]
        and x["n"] >= 15
        and x["key"] in labels
        and labels[x["key"]]["settled"] < t
    ]
    keys = [x["key"] for x in rows]
    require(
        len(keys) == len(set(keys))
        and all(x["stamp"] < labels[x["key"]]["settled"] for x in rows)
    )
    info = {
        "cutoff": t,
        "count": len(rows),
        "latest": max([labels[k]["settled"] for k in keys] + [0]),
        "digest": sha256("\n".join(sorted(keys)).encode()).hexdigest(),
    }
    if len(rows) < 100:
        return info, None
    raw = np.asarray([vector(r) for r in rows], float)
    y = np.clip(
        np.array([[labels[k]["ordinary"], labels[k]["protected"]] for k in keys]), -2, 2
    )
    mean = raw.mean(axis=0)
    width = np.maximum(0.1, raw.std(axis=0))
    z = (raw - mean) / width
    center = y.mean(axis=0)
    coeff = np.linalg.solve(
        z.T @ z + np.eye(len(FIELDS)) * len(rows) / 4, z.T @ (y - center)
    )
    require(np.isfinite(coeff).all())

    def predict(r):
        require(r["n"] >= 15 and r["valid"] and cutoff(r["stamp"]) == t)
        return (center + ((vector(r) - mean) / width) @ coeff).tolist()

    return info, predict


def forecast(rows, training, labels):
    cache = {}
    decisions = []
    for r in rows:
        t = cutoff(r["stamp"])
        if t not in cache:
            cache[t] = fit(training, labels, t)
        _, predict = cache[t]
        a = b = None
        choose = accept = 0
        if predict and r["valid"] and r["n"] >= 15:
            a, b = predict(r)
            choose = int(a > max(0.0, b))
            accept = int(max(a, b) > 0)
        decisions.append(
            dict(
                **r,
                cutoff=t,
                ordinary_hat=a,
                protected_hat=b,
                choose=choose,
                accept=accept,
            )
        )
    return decisions, [cache[k][0] for k in sorted(cache)]


def action(row, label):
    """Return (eligible, use normal PA48 management)."""
    if label not in VARIANTS:
        raise ValueError("invalid entry or exit rule")
    gate = {
        "clean": "clean",
        "hold_only": "hold",
        "selective": "accept",
        "positive_sync": "accept",
    }.get(label)
    arm = {
        "context": "hold",
        "clean": "hold",
        "hold_only": "hold",
        "forecast": "choose",
        "selective": "choose",
    }.get(label)
    return (
        bool(int(row[gate])) if gate else True,
        bool(int(row[arm])) if arm else label == "union",
    )
