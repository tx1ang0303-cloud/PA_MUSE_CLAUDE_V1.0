"""Independent fits by least squares and mark-to-market reconstruction from minute bars."""

import json
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from archive import HERE, utc
from channel import period, plans
from compare import export, loadcsv
from final_check17 import setup
from stage_inputs import config, parse
from stage_rank import FEATURES, inputs
from stage_study import vector
from swing_study import cash_cap
from verify_minute import audit, require, same


def check_grades(args):
    origin = loadcsv(args.dest / "observations.csv")
    obs = {r["key"]: r for r in origin + loadcsv(args.confirm / "holdout.csv")}
    eligible = set()
    for f in ["products", "confirmation"]:
        eligible.update(json.loads((HERE / (f + ".json")).read_text()))
    for row in obs.values():
        require((row["symbol"] in eligible) == (row["reserved"] == "0"))
    groups = defaultdict(list)
    for row in loadcsv(args.confirm / "decisions.csv"):
        groups[int(row["asof"]), row["market"]].append(row)
    checked = trained = 0
    frame = pd.read_csv(args.dest / "swing.csv", float_precision="round_trip")
    frame = frame[frame.symbol.isin(eligible) & (frame.missing == 0)].copy()
    frame["wk"] = (frame.signal + 8 * 3600 + 3 * 86400) // 604800
    for (t, m), batch in groups.items():
        require((t + 8 * 3600 + 3 * 86400) % 604800 == 0)
        g = frame[
            (frame.market == m)
            & (frame.exit_end < t)
            & (frame.signal >= t - 364 * 86400)
            & (frame.signal < t - 4 * 86400)
        ]
        for r in batch:
            require(t <= int(r["signal"]) < t + 604800 and obs[r["key"]]["market"] == m)
        nw = g.wk.nunique()
        checked += len(batch)
        if len(g) < 60 or nw < 8:
            require(
                all(int(r["swing_score"]) == 0 and not r["swing_avg"] for r in batch)
            )
            continue
        trained += 1
        w = (
            1
            / (
                g.groupby("wk").signal.transform("nunique")
                * g.groupby("signal").wk.transform("size")
                * nw
            )
        ).to_numpy()
        x = np.array([vector(obs[k]) for k in g.key])
        loc = np.average(x, axis=0, weights=w)
        sd = np.average((x - loc) ** 2, axis=0, weights=w) ** 0.5
        sd[sd < 1e-8] = 1.0
        z = np.c_[np.ones(len(g)), np.clip((x - loc) / sd, -3.0, 3.0)]
        y = g.stress_r.clip(-2, 2).to_numpy()
        # Augment with penalty rows and fit using SVD instead of normal equations.
        penalty = np.c_[np.zeros(len(FEATURES)), np.eye(len(FEATURES)) * np.sqrt(0.10)]
        A = np.vstack((z * w[:, None] ** 0.5, penalty))
        b = np.r_[y * w**0.5, np.zeros(len(FEATURES))]
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        contributions = (
            pd.DataFrame(z * ((y - z @ coef) * w)[:, None])
            .groupby(g.wk.to_numpy())
            .sum()
            .to_numpy()
        )
        estimates = np.linalg.solve(A.T @ A, contributions.T)
        for r in batch:
            xx = np.r_[
                1.0, np.clip((np.asarray(vector(obs[r["key"]])) - loc) / sd, -3.0, 3.0)
            ]
            v = float(xx @ coef)
            s = float((xx @ estimates).std(ddof=1) * math.sqrt(nw))
            same(r["swing_avg"], v)
            same(r["swing_se"], s)
            require(
                int(r["swing_score"]) == min(200, max(0, math.floor(100 * (v - s))))
            )
    return {
        "score_checks": checked,
        "trained_windows": trained,
        "all_windows": len(groups),
    }


def path(row, a, f, ct):
    i, j = int(row["entry_time"]), int(row["exit_end"])
    d = int(row["side"])
    q = float(row["qty"]) * ct
    R = float(row["unit"])
    first = int(row["first"])
    t = a[:, 0].searchsorted([i, j])
    candles = a[t[0] : t[1]]
    stamp, opening, high, low, close, vol = candles.T
    require(
        len(stamp) > 0
        and np.array_equal(stamp, np.arange(i, j, 60))
        and vol[0] > 0
        and vol[-1] > 0
    )
    entry, final, half = map(float, (row["entry"], row["final_px"], row["half"]))
    left = np.ones(len(candles))
    if first:
        require(i <= first < j and not int(row["trim"]))
        left[stamp >= first] = 0.5
        idx = int((first - i) // 60)
        require((high[idx] >= half if d == 1 else low[idx] <= half) and vol[idx] > 0)
    fee = 0.0007
    gross = d * ((1 - left) * (half - entry) + left * (close - entry))
    gross[-1] = d * ((1 - left[-1]) * (half - entry) + left[-1] * (final - entry))
    costs = fee * (entry + (1 - left) * half + left * close)
    costs[-1] = fee * (entry + (1 - left[-1]) * half + left[-1] * final)
    # Settlement uses the exposure just before this minute's first trade.
    stamps = f[(f[:, 0] > i) & (f[:, 0] < j)]
    charges = np.zeros(len(stamp))
    if len(stamps):
        k = np.searchsorted(stamp, stamps[:, 0])
        charges[k] = d * opening[k] * stamps[:, 1] * left[k - 1]
    paid = charges.cumsum()
    mark = gross - costs - paid
    for key, val in [
        ("net_r", mark[-1]),
        ("stress_r", mark[-1] - costs[-1]),
        ("cost_r", costs[-1]),
        ("gross_r", gross[-1]),
        ("carry_r", paid[-1]),
    ]:
        same(row[key], val / R)
    same(row["net"], mark[-1] * q)
    same(row["peak_r"], max(0.0, np.max(mark[:-1][vol[:-1] > 0], initial=0.0)) / R)
    if row["reason"] == "stop":
        same(final, row["stop"])
    elif row["reason"] in ("time", "crossed_guard", "gap_stop"):
        same(final, opening[-1])
    else:
        same(final, row["target"])
    return mark * q, vol


def equity(year, rows, meta, lookup, label):
    start = utc(f"{year}-02-01") // 1000
    end = max([int(r["exit_end"]) for r in rows] + [start + 60])
    changes = np.zeros((end - start) // 60)
    open_count = np.zeros(len(changes))
    stale = 0
    minutes = 0
    for r in rows:
        a, f = lookup(year, r["symbol"])
        mark, vol = path(r, a, f, float(meta[r["symbol"]]["ctVal"]))
        k = (int(r["entry_time"]) - start) // 60
        changes[k : k + len(mark)] += np.diff(mark, prepend=0.0)
        open_count[k : k + len(mark)] += 1
        minutes += len(mark)
        stale += int((vol <= 0).sum())
    curve = 500.0 + np.cumsum(changes)
    same(curve[-1], 500 + sum(float(r["net"]) for r in rows))
    require(max(open_count) <= 5)
    peaks = np.maximum.accumulate(np.maximum(curve, 500))
    dd = 1 - curve / peaks
    low = int(dd.argmax())
    bars = []
    for l in range(0, len(changes), 1440):
        z = slice(l, l + 1440)
        bars.append(
            dict(
                label=label,
                day=start + l * 60,
                close=curve[z][-1],
                low=curve[z].min(),
                high=curve[z].max(),
                dd=dd[z].max(),
                slots=int(open_count[z].max()),
            )
        )
    return dict(
        minutes=minutes,
        stale=stale,
        n=len(rows),
        max_slots=int(max(open_count)),
        net=float(curve[-1] - 500),
        dd=float(dd[low]),
        peak=float(peaks[low]),
        trough=float(curve[low]),
        time=start + (low + 1) * 60,
    ), bars


def prefixes(args, items):
    # One deterministic midpoint candidate for every symbol-year with opportunities.
    grouped = defaultdict(list)
    for src in [args.dest / "observations.csv", args.confirm / "holdout.csv"]:
        for row in loadcsv(src):
            grouped[int(row["year"]), row["symbol"]].append(row)
    n = 0
    for y, s, m, _, folder, meta, _ in items:
        group = grouped.get((y, s))
        if not group:
            continue
        r = group[len(group) // 2]
        t = int(r["end"])
        a = np.load(folder / (s + ".npy"), mmap_mode="r")
        with np.load(folder / (s + ".npz")) as data:
            b, f = data["bars"], data["funding"]
        b = b[b[:, 0] + 900 <= t]
        f = f[f[:, 0] < t]
        cap = cash_cap(a[: a[:, 0].searchsorted(t)], t)
        same(cap, r["volume_cap"])
        matches = [g for g in plans(b, s, m, meta, y) if g.plan.key == r["key"]]
        require(len(matches) == 1)
        bars = period(b, m == "stock")[["end", "o", "h", "l", "c", "v"]].to_numpy()
        got = inputs(matches[0], bars, f, cap)
        for actual, expected in zip(got, vector(r), strict=True):
            same(actual, expected)
        n += 1
    require(n == len(grouped))
    return n


def verify(args):
    dest = args.confirm
    meta, _, items = setup(args)
    cache = {(y, s): folder for y, s, _, _, folder, _, _ in config(args) + items}

    @lru_cache(maxsize=32)
    def prices(y, s):
        base = cache[y, s]
        with np.load(base / (s + ".npz")) as d:
            f = d["funding"]
        return np.load(base / (s + ".npy"), mmap_mode="r"), f

    result = check_grades(args)
    result["prefixes"] = prefixes(args, config(args) + items)
    result["ledgers"] = 0
    result["portfolios"] = {}
    days = []
    for folder in (args.study, args.output, dest):
        portfolios = json.loads((folder / "results.json").read_text())
        for label, summary in portfolios.items():
            require(audit(folder, label, summary, meta) == summary["audit"])
            result["ledgers"] += 1
            if folder == dest or label.endswith(("_grade_ladder", "_room_ladder")):
                year = int(label[:4])
                rows = loadcsv(folder / (label + ".csv"))
                require(not any(int(r["trim"]) for r in rows))
                info, daily = equity(year, rows, meta, prices, label)
                info["pressure_plus_5bp"] = math.fsum(
                    float(r["stress"]) - float(r["risk"]) * float(r["cost_r"]) * 5 / 7
                    for r in rows
                )
                result["portfolios"][label] = info
                days.extend(daily)
    print(json.dumps(result, indent=1))
    export(dest / "equity.csv", days)
    with (dest / "audit.json").open("x") as w:
        json.dump(result, w, indent=1, allow_nan=False)


if __name__ == "__main__":
    verify(parse(probe=True, holdout=True))
