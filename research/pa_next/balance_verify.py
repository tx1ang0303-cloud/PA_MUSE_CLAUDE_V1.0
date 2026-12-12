"""Second implementation of weekly fits. Check admissions, paths and actual swap effects."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from allocation import quality
from archive import HERE, utc
from balance_study import CASES, CONTROL, METHODS, StudyTape, member
from compare import loadcsv
from floor_probe import readplan
from payoff_study import ranking, window
from regime_study import replay
from retention_verify import check_arrivals, check_reserves, verify_clock
from stage_study import vector
from stage_verify import path
from verify_minute import audit, require, same


def fit_check(frame, x, grades, mode, mask):
    # Drop both columns completely. Use augmented least squares with penalty rows.
    nw = frame.wk.nunique()
    if len(frame) < 60 or nw < 8:
        require(
            all(
                not g[mode + "_avg"] and not g[mode + "_se"] and g[mode] == "0"
                for g in grades
            )
        )
        return 0
    w = (
        1
        / (
            frame.groupby("wk").signal.transform("nunique")
            * frame.groupby("signal").wk.transform("size")
            * nw
        )
    ).to_numpy()
    data = np.stack(frame.x.to_list())
    if mask:
        data, x = (np.delete(v, [0, 2], axis=1) for v in (data, x))
    loc = np.average(data, axis=0, weights=w)
    sd = np.average((data - loc) ** 2, axis=0, weights=w) ** 0.5
    sd[sd < 1e-8] = 1

    def transform(a):
        return np.c_[np.ones(len(a)), np.clip((a - loc) / sd, -3.0, 3.0)]

    z, xx = transform(data), transform(x)
    n = data.shape[1]
    y = frame.stress_r.clip(-2, 2).to_numpy()
    A = np.vstack(
        (z * w[:, None] ** 0.5, np.c_[np.zeros(n), np.eye(n) * np.sqrt(0.10)])
    )
    b = np.r_[y * w**0.5, np.zeros(n)]
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    residuals = (
        pd.DataFrame(z * ((y - z @ beta) * w)[:, None])
        .groupby(frame.wk.to_numpy())
        .sum()
        .to_numpy()
    )
    dev = np.linalg.solve(A.T @ A, residuals.T)
    avg = xx @ beta
    se = (xx @ dev).std(axis=1, ddof=1) * math.sqrt(nw)
    require(
        np.allclose(
            np.array([float(g[mode + "_avg"]) for g in grades]),
            avg,
            atol=1e-8,
            rtol=1e-9,
        )
    )
    require(
        np.allclose(
            np.array([float(g[mode + "_se"]) for g in grades]), se, atol=1e-8, rtol=1e-9
        )
    )
    require(
        np.array_equal(
            [int(g[mode]) for g in grades], np.floor(100 * (avg - se)).clip(0, 200)
        )
    )
    return 1


def grades_check(src, plans, grades, meta):
    reserved = {}
    allowed = set()
    for fname, category in [
        ("products", "prior"),
        ("confirmation", "prior"),
        ("reserved", "prior"),
        ("replication", "prior"),
        ("untouched", "prior"),
        ("final_holdout", "D"),
        ("cohort_e", "E"),
        ("cohort_f", "F"),
        ("cohort_g", "G"),
    ]:
        spec = json.loads((HERE / (fname + ".json")).read_text())
        if fname in ("products", "confirmation"):
            allowed.update(spec)
        for s, v in spec.items():
            require(s not in reserved and meta[s] == v)
            reserved[s] = category
    require(
        len(meta) == len(reserved) == 437
        and len(allowed) == 111
        and sum(k == "G" for k in reserved.values()) == 34
    )
    groups = defaultdict(list)
    expected = set()
    for k, r in plans.items():
        require(
            r["cohort"] == reserved[r["symbol"]]
            and (r["symbol"] in allowed) == (r["reserved"] == "0")
        )
        year = int(r["year"])
        t = int(r["end"])
        require(
            r["year"] == r["period"] and r["end"] == r["known_at"] == r["decision_time"]
        )
        live = (
            year >= 2025
            and utc(f"{year}-02-01") // 1000
            <= t
            < utc("2025-12-28" if year == 2025 else "2026-11-27") // 1000
        )
        require(live == (r["evaluate"] == "1"))
        if not live:
            continue
        expected.add(k)
        g = grades[k]
        if r["cohort"] != "G":
            require(r["prior_grade"] == g["base"])
        w = int(g["asof"])
        require((w + 28800 + 3 * 86400) % 604800 == 0 and w <= t < w + 604800)
        groups[w, r["market"]].append(g)
    require(expected == set(grades) and len(expected) == 27332)
    frames = {}
    for label in ["swing", "reserve"]:
        df = pd.read_csv(src / (label + ".csv"), float_precision="round_trip")
        require(
            df.key.is_unique
            and len(df) == 10373
            and (df.exit_end > df.signal).all()
            and (df.missing == 0).all()
        )
        for k, t, m in zip(df.key, df.signal, df.market, strict=True):
            r = plans[k]
            require(r["symbol"] in allowed and int(r["end"]) == t and r["market"] == m)
        df["wk"] = (df.signal + 28800 + 3 * 86400) // 604800
        df["x"] = [vector(plans[k]) for k in df.key]
        df["family"] = [plans[k]["family"] for k in df.key]
        frames[label] = df
    for col in ("key", "entry", "entry_time", "signal"):
        require(frames["swing"][col].equals(frames["reserve"][col]))
    fits = 0
    for (w, m), batch in groups.items():
        x = np.array([vector(plans[g["key"]]) for g in batch])
        for label, df in frames.items():
            frame = df[
                (df.market == m)
                & (df.signal >= w - 364 * 86400)
                & (df.signal < w - 4 * 86400)
                & (df.exit_end < w)
            ]
            main, other = (
                ("base", "mirror") if label == "swing" else ("aligned", "shared")
            )
            ready = fit_check(frame, x, batch, main, False)
            fits += ready + fit_check(frame, x, batch, other, True)
            require(
                all(
                    int(g[label + "_size"]) == (len(frame) if ready else 0)
                    and g[label + "_last"]
                    == (str(int(frame.exit_end.max())) if ready else "")
                    for g in batch
                )
            )
            if label != "swing":
                continue
            for kind in ["failure", "follow"]:
                f = frame[frame.family == kind]
                ok = np.zeros(len(x), dtype=bool)
                if len(f) >= 60 and f.wk.nunique() >= 8:
                    q = (
                        pd.DataFrame(f.x.to_list())[[3, 16]]
                        .quantile([0.05, 0.95])
                        .to_numpy()
                    )
                    ok = ((x[:, [3, 16]] >= q[0]) & (x[:, [3, 16]] <= q[1])).all(axis=1)
                for flag, g in zip(ok, batch, strict=True):
                    if plans[g["key"]]["family"] != kind:
                        continue
                    require(int(g["support"]) == int(flag))
                    for k, prior in [("supported", "base"), ("inside", "shared")]:
                        require(g[k] == (g[prior] if flag else "0"))
                    require(int(g["any"]) == int(any(int(g[k]) for k in METHODS)))
    return dict(
        weeks_market=len(groups),
        fits=fits,
        checked=len(grades) * len(METHODS),
        training=len(df),
    )


def compare_swaps(out, label, v, plans, tape, eligible, events):
    requests = check_arrivals(out, label, v, plans, tape, eligible)
    rows = loadcsv(out / (label + "_receipts.csv"))
    samples = loadcsv(out / (label + "_arrivals.csv"))
    details = loadcsv(out / (label + "_components.csv"))
    require(len(details) == 64)
    a = v["attribution"]
    sums = defaultdict(float)
    pairs = set()
    for r in rows:
        l, h = r["old"], r["new"]
        require(
            quality(ranking(plans[l], "halves")) < quality(ranking(plans[h], "halves"))
        )
        if r["outcome"] == "uncertain":
            continue
        if r["outcome"] == "confirmed":
            pairs.add((l, h))
            require(float(r["risk"]) > 0)
        else:
            require(r["outcome"] == "missed" and float(r["risk"]) == 0)
        for k in ["net", "stress"]:
            group = (int(r["seed"]), r["outcome"] + "_" + k)
            for key, ratio in [(l, -float(r["old_risk"])), (h, float(r["risk"]))]:
                if key in events:
                    sums[group] += events[key][k + "_r"] * ratio
    require(a["unique"] == len(pairs))
    for i, (s, d) in enumerate(zip(samples, details, strict=True)):
        require(i == int(d["seed"]))
        for k in ["net", "stress"]:
            same(d["confirmed_" + k], sums[i, "confirmed_" + k])
            same(d["missed_" + k], sums[i, "missed_" + k])
            same(d["total_" + k], float(s["delayed_" + k]) - float(s["fifo_" + k]))
            same(
                d["total_" + k],
                sum(float(d[p + "_" + k]) for p in ["confirmed", "missed", "other"]),
            )
    for k in details[0]:
        if k != "seed":
            vals = [float(r[k]) for r in details]
            same(a[k], np.mean(vals))
            same(a["median_" + k], np.median(vals))
    return requests


def verify(src, prior, out):
    z = json.loads((out / "results.json").read_text())
    require(set(z) == {c + "_" + m for c in CASES for m in METHODS})
    obs = loadcsv(src / "universe.csv")
    plans = {r["key"]: r for r in obs}
    g = loadcsv(out / "grades.csv")
    grades = {r["key"]: r for r in g}
    require(len(plans) == len(obs) and len(g) == len(grades))
    events = json.loads((out / "events.json").read_text())
    counts = defaultdict(int)
    with StudyTape(src) as tape:
        counts.update(grades_check(src, plans, grades, tape.meta))
        require(set(events) <= {k for k, r in grades.items() if r["any"] == "1"})
        for k, g in grades.items():
            if g["any"] == "0":
                continue
            row = plans[k]
            p = readplan(row)
            a, f = tape.prices(row["period"], p.symbol)
            trace = []
            event = replay(
                p,
                row,
                tape.meta,
                {p.symbol} if row["cohort"] == "D" else set(),
                a,
                f,
                rule="reserve",
                trace=trace,
            )
            require(event == events.get(k))
            if not event:
                continue
            e = event
            require(
                not e["missing"] and e["side"] * (e["stop"] - e["initial_stop"]) >= 0
            )
            path(dict(e, qty=1.0, net=e["unit"] * e["net_r"]), a, f, 1.0)
            verify_clock("reserve", e, p, float(tape.meta[p.symbol]["tickSz"]), a, f)
            counts["reserve_checks"] += check_reserves(trace, p, e, a, f)
            counts["path_checks"] += 1
        for name, v in z.items():
            case, mode = name.split("_")
            eligible = {
                k for k, g in grades.items() if member(plans[k], case) and int(g[mode])
            }
            if case in CONTROL and mode == "base":
                for ext in (".csv", "_decisions.csv"):
                    require(
                        (prior / (case + "_reserve" + ext)).read_bytes()
                        == (out / (name + ext)).read_bytes()
                    )
                    counts["controls"] += 1
            require(v["audit"] == audit(out, name, v, tape.meta))
            require(v["flow"]["admitted"][0] == len(eligible))
            counts["accounts"] += 1
            for r in loadcsv(out / (name + "_decisions.csv")):
                k = r["key"]
                require(
                    k in eligible
                    and int(r["score"]) == quality(ranking(plans[k], "halves"))
                )
                counts["decisions"] += 1
            t = loadcsv(out / (name + ".csv"))
            days = loadcsv(out / (name + "_daily.csv"))
            same(v["intraday"]["dd"], max(float(q["dd"]) for q in days))
            for r in t:
                e = events[r["key"]]
                for k in (
                    "net_r",
                    "stress_r",
                    "exit_end",
                    "entry_time",
                    "red",
                    "peak_r",
                    "first",
                ):
                    same(e[k], r[k])
            periods = window(case)
            for section, stats in v["sections"].items():
                if section == "total":
                    sub = t
                elif section in ("stock", "crypto"):
                    sub = [r for r in t if r["market"] == section]
                else:
                    i = int(section[1:])
                    sub = [
                        r for r in t if periods[i - 1] <= int(r["signal"]) < periods[i]
                    ]
                require(len(sub) == stats["n"])
                for k in ("net", "stress", "red", "risk"):
                    same(stats[k], math.fsum(float(r[k]) for r in sub))
            if mode in ("base", "shared", "mirror"):
                counts["receipts"] += compare_swaps(
                    out, name, v, plans, tape, eligible, events
                )
                counts["sequences"] += 64
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ["src", "prior", "out", "audit"]:
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    result = verify(args.src, args.prior, args.out)
    with args.audit.open("x") as f:
        json.dump(result, f, indent=1)
    print(result)
