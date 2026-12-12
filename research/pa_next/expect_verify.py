"""Rebuild weekly permissions from settled shadow rows and test truncated prices."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from archive import utc
from channel import opening, plans
from compare import loadcsv
from expect_study import configuration, parse
from swing_study import cash_cap
from verify_minute import audit, require, same

DAY = 86400
WEEK = 7 * DAY


def monday_independent(t):
    ts = pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert("Asia/Shanghai")
    return int((ts.normalize() - pd.Timedelta(days=ts.dayofweek)).timestamp())


def rebuild(folder, allowed):
    # No imports of entry_gate or its acceptance function for this calculation.
    raw = pd.read_csv(folder / "shadow.csv")
    data = raw[raw.reserved == 0].copy()
    require(set(data.symbol) <= allowed)
    log = pd.read_csv(folder / "training.csv")
    require(len(data) == len(log) and set(log.key) == set(data.key))
    data["week"] = [monday_independent(t) for t in data.signal]
    by = {k: g for k, g in data.groupby(["market", "family", "side"])}
    seen = {}
    empty = data.iloc[:0]
    for r in pd.read_csv(folder / "evidence.csv").itertuples():
        key = r.market, r.family, r.side
        start = r.asof - 26 * WEEK
        end = r.asof - 4 * DAY
        require(r.asof == monday_independent(r.asof) and r.cutoff == end)
        group = by.get(key, empty)
        pool = group[(group.signal >= start) & (group.signal < end)]
        valid = pool[(pool.exit_end < r.asof) & (pool.missing == 0)]
        require(r.invalid == len(pool) - len(valid))
        require(len(valid) == r.fills)
        require(r.last_close == (int(valid.exit_end.max()) if len(valid) else 0))
        require(r.last_signal == (int(valid.signal.max()) if len(valid) else 0))
        weekly = valid.groupby("week")[["net_r", "stress_r"]].mean()
        require(len(weekly) == r.weeks)
        base, stress = valid.net_r.sum(), valid.stress_r.sum()
        same(base, r.base_total)
        same(stress, r.stress_total)
        lower = -np.inf
        if len(weekly):
            same(weekly.net_r.mean(), r.base_weekly)
            same(weekly.stress_r.mean(), r.stress_weekly)
        if len(weekly) > 1:
            lower = weekly.stress_r.mean() - weekly.stress_r.sem()
            same(lower, r.stress_floor)
        mean = bool(
            not r.invalid
            and len(valid) >= 30
            and len(weekly) >= 8
            and weekly.net_r.mean() > 0
            and base > 0
        )
        robust = bool(mean and lower > 0 and stress > 0)
        require(robust == (r.state == "eligible"))
        seen[(r.asof, *key)] = int(mean), int(robust)
    return seen


def validate(args):
    specs, tables, cohorts = configuration(args)
    folder = args.dest
    known = {s for _, s, _, held, _ in tables if not held}
    evidence = rebuild(folder, known)
    metrics = json.loads((folder / "expectancy.json").read_text())
    indexed = defaultdict(dict)
    ready = 0
    count = 0
    actions = 0
    for year, cohort, symbols in cohorts:
        candidates = loadcsv(folder / (cohort + "_scored.csv"))
        keys = {"all": set(), "robust": set(), "mean": set()}
        for r in candidates:
            require(r["symbol"] in symbols)
            stamp = int(r["end"])
            expected = monday_independent(stamp)
            require(int(r["asof"]) == expected and int(r["last_close"]) < expected)
            require(
                (int(r["mean"]), int(r["robust"]))
                == evidence[expected, r["market"], r["family"], int(r["side"])]
            )
            require(int(r["reserved"]) == int(r["symbol"] not in known))
            for rule in keys:
                if rule == "all" or int(r[rule]):
                    keys[rule].add(r["key"])
            indexed[year, r["symbol"]][r["key"]] = r
            count += 1
        for rule in keys:
            label = cohort + "_" + rule + "_bounded"
            m = metrics[label]
            require(audit(folder, label, m, specs) == m["reconstruction"])
            require(len(keys[rule]) == m["account"]["plans"])
            eligible = keys[rule]
            for d in loadcsv(folder / (label + "_decisions.csv")):
                require(d["key"] in eligible)
                require(
                    float(d["margin"])
                    <= float(indexed[year, d["symbol"]][d["key"]]["volume_cap"]) + 1e-9
                )
                actions += 1
            for x in loadcsv(folder / (label + "_changes.csv")):
                require(x["new"] in eligible and x["old"] in eligible)
                require(
                    float(x["old_risk"]) >= float(x["new_risk"])
                    and float(x["old_margin"]) >= float(x["new_margin"])
                )
    full = loadcsv(folder / "shadow.csv")
    all_events = defaultdict(list)
    for row in full:
        year = int(pd.Timestamp(int(row["signal"]) + 28800, unit="s").year)
        all_events[year, row["symbol"]].append(row)
    for year, s, m, held, cache in tables:
        with np.load(cache / (s + ".npz")) as z:
            raw = z["bars"]
        a = np.load(cache / (s + ".npy"), mmap_mode="r")

        def rebuild_signals(b):
            if args.opening and m == "stock":
                return opening(b, s, specs[s])
            return plans(b, s, m, specs[s], year)

        result = rebuild_signals(raw)
        lookup = {g.plan.key: g for g in result}
        for month in [10, 12] if year == 2024 else [6, 9, 11]:
            cut = utc(f"{year}-{month:02}-01") // 1000
            require(
                rebuild_signals(raw[raw[:, 0] < cut])
                == [g for g in result if g.plan.end <= cut]
            )
            ready += 1
        for key, r in indexed[year, s].items():
            g = lookup[key]
            same(g.partial, r["partial"])
            for name in ("entry", "stop", "target", "end", "known_at"):
                same(getattr(g.plan, name), r[name])
            same(r["volume_cap"], cash_cap(a, g.plan.end))
        for e in all_events[year, s]:
            g = lookup[e["key"]]
            i = int(a[:, 0].searchsorted(int(e["entry_time"])))
            bar = a[i]
            require(bar[0] == int(e["entry_time"]) and bar[5] > 0)
            same(bar[5], e["turnover"])
            p = g.plan
            require(p.end <= bar[0] < p.expiry)
            require((bar[2] if p.side == 1 else -bar[3]) >= p.side * p.entry)
            require(p.side * (bar[1] - float(e["entry"])) <= 0)
            require(p.side * (float(e["entry"]) - p.entry) <= p.entry * 0.0005 + 1e-10)
            same(
                float(e["gross_r"]) - float(e["cost_r"]) - float(e["carry_r"]),
                e["net_r"],
            )
            same(float(e["net_r"]) - float(e["cost_r"]), e["stress_r"])
    return dict(
        evidence_cells=len(evidence),
        candidate_checks=count,
        price_prefixes=ready,
        ledgers=len(metrics),
        reservations=actions,
        unique_shadow_fills=len(full),
    )


if __name__ == "__main__":
    print(json.dumps(validate(parse()), indent=1))
