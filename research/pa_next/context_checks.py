"""Rebuild record legs, day context and training stamps independently of routing."""

import itertools
import json
from datetime import datetime
from decimal import Decimal as D
from hashlib import sha256

import numpy as np

from archive import TZ
from compare import loadcsv
from context50 import FIELDS
from opening_paths import read
from opening_range import calendar
from opening_review import independent_cost
from recent_inputs import SHIFT
from room_features import FEATURES
from room_review import keyed, verify_fit, verify_geometry
from slice_review import check_path
from verify_minute import require, same


def records(hi, cl):
    records = [j for j, value in enumerate(hi) if not j or value > max(hi[:j])]
    return 1 + sum(
        any(cl[i] < cl[i - 1] for i in range(a + 1, b))
        for a, b in itertools.pairwise(records)
    )


def structure(row, p, previous, now):
    d = p.side
    up = records(d * now[:, 2 if d == 1 else 3], d * now[:, 4])
    down = records(-d * now[:, 3 if d == 1 else 2], -d * now[:, 4])
    bars = previous[previous[:, 5] > 0]
    viable = len(bars) > 0 and max(bars[:, 2]) > min(bars[:, 3])

    def strong(o, h, l, c):
        a, b, x, y = [D(str(q)) for q in (o, h, l, c)]
        return b > x and d * (y - a) * 2 >= b - x and 2 * d * (2 * y - b - x) >= b - x

    good = [strong(*b[1:5]) for b in now]
    drive = any(
        good[i - 1] and good[i] and d * (now[i, 4] - now[i - 1, 4]) > 0
        for i in range(max(1, len(now) - 5), len(now))
    )
    x = {
        "up": up,
        "down": down,
        "bars": len(now),
        "follow": int(drive),
        "valid": int(viable),
    }
    blocked = reclaim = prior = escape = False
    body = position = gap = 0.0
    if viable:
        o, h, l, c = bars[0, 1], max(bars[:, 2]), min(bars[:, 3]), bars[-1, 4]
        prior = strong(o, h, l, c)
        edge = l if d > 0 else h
        escape = d * (now[-1, 4] - (h if d > 0 else l)) > 0
        reclaim = d * (now[-1, 4] - edge) > 0 and (
            min(now[:, 3]) <= l if d > 0 else max(now[:, 2]) >= h
        )
        blocked = any(
            min(p.entry, p.partial) < v < max(p.entry, p.partial) for v in [h, l]
        )
        body = d * (c - o) / (h - l)
        position = d * (c - edge) / (h - l)
        gap = d * (now[0, 1] - c) / (h - l)
    clear = viable and not blocked and up < 3
    ok = (
        (down > 1 and (reclaim or drive))
        if row["family"] == "rejection"
        else (d * (now[-1, 4] - now[0, 1]) > 0 and (prior or drive))
    )
    x.update(
        prev_body=body,
        prev_position=position,
        gap=gap,
        escape=escape,
        reclaim=reclaim,
        blocked=blocked,
        strong_prior=prior,
        clean=clear,
        hold=clear and ok,
    )
    for field, num in x.items():
        same(num, row[field])


def check_data(src, pa48, pa49, dest, tape, train):
    db = read(pa48)
    old = keyed(loadcsv(pa48 / "evidence.csv"))
    current = keyed(loadcsv(dest / "decisions.csv"))
    require(current.keys() == db.plans.keys() == old.keys())
    days = list(calendar())
    starts = {a: i for i, (a, b) in enumerate(days)}
    with np.load(src / "sessions.npz") as z:
        series = dict(z)
    verify_fit(
        old,
        loadcsv(pa48 / "snapshots.csv"),
        keyed(loadcsv(train / "evidence.csv")),
        keyed(loadcsv(train / "resolved.csv")),
    )
    for k, r in current.items():
        p = db.plans[k]
        prev = old[k]
        require(
            all(
                r[name] == prev[name]
                for name in (
                    "family",
                    "key",
                    "market",
                    "symbol",
                    "positive",
                    "rank",
                    "n",
                    "stamp",
                )
            )
        )
        for field in FEATURES:
            same(r[field], prev[field])
        a = series[p.symbol]
        verify_geometry(prev, p, db.table[k], days, starts, a, tape)
        t = int(db.table[k]["session"])
        i = starts[t]
        low, high = days[i - 1]
        require(
            i > 0
            and (int(r["yesterday"]), int(r["previous_end"]), int(r["session"]))
            == (low, high, t)
        )
        a0, a1, b0, b1 = a[:, 0].searchsorted([low, high, t, p.end])
        require(900 * (a1 - a0) == high - low and 900 * (b1 - b0) == p.end - t)
        structure(r, p, a[a0:a1], a[b0:b1])
    book = json.loads((pa49 / "exits.json").read_text())
    for label in ("union", "slice_sync"):
        require(book[label].keys() == db.events["runner"].keys())
        for k, x in book[label].items():
            check_path(x, db.events["runner"][k], db.plans[k], tape, label)
    return current, book


def realized(x, fee=19, stress=True):
    gross, charge = independent_cost(dict(x, units=1), fee)
    extra = 0.0
    if stress:
        if x.get("slice_time", 0):
            extra += x["trim_px"] * 0.00025
        if x["reason"] not in ("gap_target", "target", "time"):
            extra += x["final_px"] * (0.00025 if x["first"] or x["trim"] else 0.0005)
    return (gross - charge - extra) / x["unit"] - x["carry_r"]


def audit_fit(scored, snapshots, training, bank):
    def design(r):
        return np.array(
            [
                min(float(r[v]), 3) if v in ("up", "down") else float(r[v])
                for v in FIELDS
            ]
        )

    index = {int(r["cutoff"]): r for r in snapshots}
    require(
        len(index) == len(snapshots)
        and set(index) == {int(x["cutoff"]) for x in scored.values()}
    )
    for stamp, meta in index.items():
        keys = sorted(
            k
            for k, x in bank["union"].items()
            if int(training[k]["rank"]) < 13
            and int(training[k]["n"]) >= 15
            and int(training[k]["valid"])
            and max(x["exit_end"], bank["slice_sync"][k]["exit_end"]) < stamp
        )
        require(sha256("\n".join(keys).encode()).hexdigest() == meta["digest"])
        same(len(keys), meta["count"])
        same(max([bank["union"][k]["exit_end"] for k in keys] + [0]), meta["latest"])
        if len(keys) >= 100:
            x = np.stack([design(training[k]) for k in keys])
            y = np.clip(
                [[realized(bank[u][k]) for u in ("union", "slice_sync")] for k in keys],
                -2,
                2,
            )
            center, width = x.mean(0), np.maximum(x.std(0), 0.1)
            z = np.column_stack([np.ones(len(x)), (x - center) / width])
            system = np.vstack([z, np.eye(z.shape[1])[1:] * np.sqrt(len(keys) / 4)])
            rhs = np.vstack([y, np.zeros((len(FIELDS), 2))])
            weights = np.linalg.lstsq(system, rhs, rcond=None)[0]
        for r in scored.values():
            if int(r["cutoff"]) != stamp:
                continue
            moment = int(r["stamp"])
            dt = datetime.fromtimestamp(moment, TZ)
            expected = (
                SHIFT
                if moment >= SHIFT
                else int(datetime(dt.year, dt.month, 1, tzinfo=TZ).timestamp())
            )
            require(stamp == expected)
            if len(keys) < 100 or not int(r["valid"]) or int(r["n"]) < 15:
                require(
                    not r["ordinary_hat"]
                    and not r["protected_hat"]
                    and r["accept"] == r["choose"] == "0"
                )
                continue
            a, b = np.r_[1.0, (design(r) - center) / width] @ weights
            same(a, r["ordinary_hat"])
            same(b, r["protected_hat"])
            same(a > 0 and a > b, r["choose"])
            same(a > 0 or b > 0, r["accept"])
