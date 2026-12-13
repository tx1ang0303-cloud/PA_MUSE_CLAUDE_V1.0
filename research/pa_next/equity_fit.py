"""PA62: a single two-exit forecast, aligned with the capital charged for a gap."""

import sys
from hashlib import sha256
from math import isfinite
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_fit import collect, evidence
from compare import export, loadcsv
from edge_budget import shock_rate
from minute import unit
from older_fit import RIGHT, calls, earlier
from opening_paths import read
from pair_review import idx
from quota_stream import manifest as previous
from room_features import FEATURES
from room_forecast import cutoff, realized, score
from room_transfer import fitted
from runner_paths import load
from verify_minute import require, same

YEAR = 365 * 86400
FACTOR = ("standard", "stress", "annual", "both")
KEEP = ("key", "stamp", "symbol", "market", "family", "rank", "panel", "pattern", "n")


def manifest():
    previous()
    rule = (
        Path(__file__)
        .with_name("equity62_rank.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(rule).hexdigest()
        == "9c332405a4758499d03ad0f011b238a5a4a7e9ffe6432c8ba1a355ec28a3e389"
    )
    text = (
        Path(__file__)
        .with_name("equity62_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(text).hexdigest()
        == "667b855cfda4cd3166cf02ddc2ecce2a281e0805f9523fa810dbb950a6aef5d0"
    )


def label(x, weight):
    value = x["net_r"]
    if (
        not isfinite(weight)
        or not 0 < weight <= 1
        or not isfinite(value)
        or x["green"] not in (0, 1)
    ):
        raise ValueError("invalid two-stage outcome")
    return {
        "settled": x["settled"],
        "dead": 1 - x["green"],
        "net_r": max(-2.0, min(2.0, value)) * weight,
    }


def train_set(rows, labels, plans):
    out = []
    for r in rows:
        k = r["key"]
        if r["n"] < 15 or not 1 <= r["rank"] <= 12 or k not in labels:
            continue
        p = plans[k]
        require(
            p.end == r["stamp"] < labels[k]["settled"]
            and p.market == r["market"]
            and p.symbol == r["symbol"]
        )
        risk = shock_rate(p, 0.02) * p.entry * 1.001
        mult = unit(p) / risk
        y = label(labels[k], mult)
        out.append(
            dict(
                key=k,
                stamp=p.end,
                rank=r["rank"],
                n=r["n"],
                **{f: r[f] for f in FEATURES},
                **y,
                base=label(labels[k], 1.0)["net_r"],
                risk=risk,
                ratio=mult,
            )
        )
    require(len(out) == len(idx(out, "key")))
    return out


def fit_one(train, t, arm):
    if arm not in FACTOR:
        raise ValueError("unknown fit")
    start = t - YEAR if arm in ("annual", "both") else 0
    rows = [r for r in train if start <= r["stamp"] < t and r["settled"] < t]
    values = {
        r["key"]: dict(r, net_r=r["net_r"] if arm in ("both", "stress") else r["base"])
        for r in rows
    }
    info, fn = score(rows, values, t)
    require(len(rows) == info["count"] and info["latest"] < t)
    return info, fn


def classify(r, info, fn):
    if r["n"] < 15:
        return None, None, "history"
    if fn is None:
        return None, None, "training"
    risk, value = fn(r)
    if not isfinite(value) or not isfinite(risk):
        raise ValueError("invalid score")
    why = "value" if value <= 0 else "risk" if risk >= info["base_dead"] else "pass"
    return risk, value, why


def predict(group, train, old, current, targets, reference):
    base = idx(calls(group, train, old, current, targets)[0], "key")
    meta, rows, cache = [], [], {}
    data = train_set(train, current, reference)
    for r in targets:
        k = r["key"]
        v = base[k]
        t = cutoff(r["stamp"])
        require(t <= r["stamp"] and int(r["history_end"]) < r["stamp"])
        x = dict(
            group=group,
            **{f: r[f] for f in KEEP},
            cutoff=t,
            legacy=v["legacy"],
            prior=int(v["legacy"] and v["closed"]),
        )
        for arm in FACTOR:
            if (arm, t) not in cache:
                info, fn = cache[arm, t] = fit_one(data, t, arm)
                meta.append(dict(group=group, arm=arm, **info))
            info, fn = cache[arm, t]
            prob, value, why = classify(r, info, fn)
            x[arm] = int(why == "pass")
            x[arm + "_cause"] = why
            x[arm + "_risk"] = prob
            x[arm + "_value"] = value
            if arm == "standard":
                require(x[arm] == v["closed"])
                if value is not None:
                    same(prob, v["closed_risk"])
                    same(value, v["closed_value"])
            if arm in ("stress", "both"):
                before = "standard" if arm == "stress" else "annual"
                require(prob == x[before + "_risk"])
        x["veto"] = int(x["prior"] and x["both"])
        rows.append(x)
    return rows, meta, [dict(group=group, **r) for r in data]


def run(root, dest, expected=None):
    manifest()
    db = read(root / "earlypath")
    early, past, now = earlier(db, root / "early")
    later = root / "later"
    late, old = fitted(later / "fit")
    rows = evidence(later)
    ny = read(later / "ny")
    plans = ny.plans
    ranked = [r for r in rows if r["panel"] == "ny"]
    with StudyTape(later) as tape:
        aligned = realized(ny, tape)
    require(set(plans) == set(idx(ranked, "key")))
    for r in ranked:
        same(r["rank"], ny.table[r["key"]]["rank"])
    bank = load(root / "bank")["halves"]
    current = collect(later, rows, bank)
    bykey = idx(rows, "key")
    for r in late:
        if r["n"] >= 15 and r["rank"] <= 12:
            k = r["key"]
            require((k in old) == (k in current) and bykey[k]["panel"] == "ny")
            for f in FEATURES:
                same(r[f], bykey[k][f])
    require(max(x["stamp"] for x in early) < RIGHT <= min(x["stamp"] for x in late))
    baseline = {
        (x["case"], x["key"]): x
        for x in loadcsv(root / "fit" / "calls.csv")
        if x["case"] in ("original", "history", "extend")
    }
    flags = []
    models = []
    train = []
    for group, data, a, b, test, src in [
        ("history", early, past, now, early, db.plans),
        ("original", late, old, current, rows, plans),
        (
            "extend",
            early + late,
            past | old,
            now | current,
            [r for r in rows if r["panel"] == "ny"],
            db.plans | plans,
        ),
        ("aligned", ranked, aligned, current, ranked, plans),
        (
            "aligned_more",
            early + ranked,
            past | aligned,
            now | current,
            ranked,
            db.plans | plans,
        ),
    ]:
        calls_, meta, training = predict(group, data, a, b, test, src)
        for r in calls_:
            if r["panel"] == "ny" and not group.startswith("aligned"):
                x = baseline.pop((group, r["key"]))
                for field in ("stamp", "pattern", "legacy", "rank"):
                    same(r[field], x[field])
                same(x["closed"], r["standard"])
        flags.extend(calls_)
        models.extend(meta)
        train.extend(training)
        print(group, len(calls_), len(training))
    require(not baseline)
    dest.mkdir()
    for name, z in [("calls", flags), ("models", models), ("training", train)]:
        export(dest / (name + ".csv"), z)
    if expected:
        require(inventory(expected) == inventory(dest))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
