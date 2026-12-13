"""Offline score attribution and strictly as-of PA64 specialist."""

import sys
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_fit import evidence
from compare import export, loadcsv
from edge_budget import shock_rate
from minute import unit
from opening_paths import read
from pair_review import idx
from room_features import FEATURES
from room_forecast import cutoff, realized, score
from room_transfer import fitted
from rotate_stream import manifest as prior
from verify_minute import require, same

ARMS = ("dual", "either", "current", "positive", "quintile", "shape", "shape_rank")


def manifest():
    prior()
    text = (
        Path(__file__)
        .with_name("cohort64_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(text).hexdigest()
        == "9c95ae71f94f2081e9fb8c59fbe76621f96595b44b6cc5aa8e20b4c6b9924762"
    )


def scan(info, fn, x):
    if not fn or x["n"] < 15:
        return None, None, "history" if x["n"] < 15 else "training"
    risk, value = fn(x)
    if not 0 <= risk <= 1 or not isfinite(value):
        raise ValueError("invalid forecast")
    return (
        risk,
        value,
        "value" if value <= 0 else "risk" if risk >= info["base_dead"] else "pass",
    )


def select(old, now, v, threshold):
    if type(old) is not bool or type(now) is not bool:
        raise ValueError("invalid gate")
    if v is not None and not (isfinite(v) and isfinite(threshold)):
        raise ValueError("invalid cutoff")
    if now and (v is None or v <= 0):
        raise ValueError("missing positive forecast")
    return {
        "dual": int(old and now),
        "either": int(old or now),
        "current": int(now),
        "positive": int(v is not None and v > 0),
        "quintile": int(v is not None and v >= threshold),
    }


def decode(r):
    return dict(
        key=r["key"],
        stamp=int(r["stamp"]),
        rank=int(r["rank"]),
        n=int(r["n"]),
        **{f: float(r[f]) for f in FEATURES},
    )


def datasets(root, fit):
    features = idx(
        evidence(root / "later") + loadcsv(root / "fit" / "early.csv"), "key"
    )
    ny = read(root / "later" / "ny")
    plans = (
        ny.plans
        | read(root / "earlypath").plans
        | read(root / "later" / "extra").plans
        | read(root / "later" / "fresh").plans
    )
    early = read(root / "earlypath")
    with StudyTape(root / "early") as a, StudyTape(root / "later") as b:
        past = realized(early, a)
        wide = realized(ny, b)
    _, small = fitted(root / "later" / "fit")
    pooled = defaultdict(dict)
    for r in loadcsv(fit / "training.csv"):
        group, k = r["group"], r["key"]
        x = features[k]
        require(k not in pooled[group])
        pooled[group][k] = dict(
            **decode(r),
            settled=int(r["settled"]),
            dead=int(r["dead"]),
            net_r=float(r["base"]),
            pattern=int(x["pattern"]),
        )
    calls = defaultdict(list)
    for row in loadcsv(fit / "calls.csv"):
        calls[row["group"]].append(row)
    require(pooled.keys() == calls.keys())
    for group, part in pooled.items():
        old = (small if group in ("extend", "original") else wide) | past
        rows = []
        for k, r in part.items():
            require(
                k in old
                and r["stamp"] < r["settled"]
                and r["stamp"] < old[k]["settled"]
            )
            rows.append(
                dict(
                    **r,
                    old_dead=old[k]["dead"],
                    old_net=old[k]["net_r"],
                    old_end=old[k]["settled"],
                )
            )
        yield group, rows, calls[group], features, plans


def train(rows, t, label):
    def values(r):
        if label == "old":
            return {
                "dead": r["old_dead"],
                "net_r": r["old_net"],
                "settled": r["old_end"],
            }
        return {k: r[k] for k in ("dead", "net_r", "settled")}

    if label not in ("old", "std", "matched"):
        raise ValueError("unknown target")
    eligible = [x for x in rows if label != "matched" or x["pattern"]]
    labels = {r["key"]: values(r) for r in eligible}
    return score(eligible, labels, t)


def evaluate(group, rows, calls, features, plans, output):
    models = {}
    for row in calls:
        k = row["key"]
        x = features[k]
        p = plans[k]
        z = decode(x)
        t = cutoff(z["stamp"])
        require(
            t == int(row["cutoff"])
            and p.end == z["stamp"] == int(row["stamp"])
            and int(x["history_end"]) < p.end
            and int(row["rank"]) == z["rank"]
            and int(row["pattern"]) == int(x["pattern"])
            and int(row["n"]) == z["n"]
        )
        if t not in models:
            models[t] = {}
            for label in ("old", "std", "matched"):
                meta, fn = train(rows, t, label)
                models[t][label] = meta, fn
                output["models"].append(dict(group=group, label=label, **meta))
        result = {
            v: row[v]
            for v in (
                "group",
                "panel",
                "key",
                "stamp",
                "symbol",
                "rank",
                "n",
                "market",
                "family",
                "pattern",
                "cutoff",
            )
        }
        for label, (meta, fn) in models[t].items():
            risk, value, why = scan(meta, fn, z)
            result.update(
                {label + "_value": value, label + "_risk": risk, label + "_cause": why}
            )
            if label == "std":
                require(why == row["standard_cause"])
                if value is not None:
                    same(value, row["standard_value"])
                    same(risk, row["standard_risk"])
        require(int(result["old_cause"] == "pass") == int(row["legacy"]))
        std, spec = result["std_value"], result["matched_value"]
        flags = select(
            result["old_cause"] == "pass",
            result["std_cause"] == "pass",
            std,
            models[t]["std"][0]["threshold"],
        )
        flags["shape"] = int(spec is not None and spec > 0)
        flags["shape_rank"] = int(
            spec is not None and spec >= models[t]["matched"][0]["threshold"]
        )
        require(
            flags["dual"] == int(row["prior"])
            and flags["current"] == int(row["standard"])
        )
        require(not flags["either"] or std is not None)
        fraction = unit(p) / (shock_rate(p, 0.02) * p.entry * 1.001)
        require(0 < fraction <= 1)
        output["calls"].append(dict(**result, ratio=fraction, **flags))


def run(root, fit, dest, expected=None):
    manifest()
    tables = defaultdict(list)
    for group, rows, calls, features, plans in datasets(root, fit):
        tables["training"].extend(dict(group=group, **x) for x in rows)
        evaluate(group, rows, calls, features, plans, tables)
        print(group, len(rows), len(calls), flush=True)
    dest.mkdir()
    for name, x in tables.items():
        export(dest / (name + ".csv"), x)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
