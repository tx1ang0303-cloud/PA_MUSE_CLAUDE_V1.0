"""Prediction of realized two-stage payoffs using only previously settled paths."""

import sys
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from context_checks import realized as net
from pair_review import idx
from room_features import FEATURES
from room_forecast import cutoff, realized, score
from room_transfer import fitted
from route_signal import routes
from runner_paths import load
from runner_paths import manifest as parent
from verify_minute import require, same

ARMS = ("legacy", "current", "closed", "equation", "rescue")
SOURCES = ("ny", "extra", "fresh")


def manifest():
    parent()
    require(
        sha256(
            Path(__file__)
            .with_name("payoff59_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "011b9380c05a489736bfc17a3cdf7165db60b575d24be0d3bf40d8edec3a309a"
    )


def evidence(root):
    rows = []
    for panel in SOURCES:
        flags = idx(loadcsv(root / panel / "structure.csv"), "key")
        for f in loadcsv(root / panel / "evidence.csv"):
            k = f["key"]
            x = flags.pop(k)
            require(
                all(
                    f[v] == x[v]
                    for v in (
                        "key",
                        "positive",
                        "rank",
                        "symbol",
                        "market",
                        "side",
                        "stamp",
                        "family",
                    )
                )
            )
            require(
                int(f["history_end"]) < int(f["stamp"]) and 1 <= int(f["rank"]) <= 24
            )
            for v in FEATURES:
                f[v] = float(f[v])
            for v in ("stamp", "n", "rank"):
                f[v] = int(f[v])
            rows.append(
                dict(**f, panel=panel, pattern=int(routes(x, raw=True)["turn_only"]))
            )
        require(not flags)
    require(len(idx(rows, "key")) == 3403)
    return rows


def collect(root, rows, bank):
    # Outcomes are separated from signal information and only joined after settlement.
    out = {}
    for name in ("joint", "fresh"):
        subset = {
            x["key"]: bank[x["key"]]
            for x in rows
            if x["key"] in bank and (x["panel"] == "fresh") == (name == "fresh")
        }
        with StudyTape(root if name == "joint" else root / name) as tape:
            y = realized(SimpleNamespace(events={"runner": subset}), tape)
        for k, x in y.items():
            same(x["net_r"], net(bank[k], 14, False))
            require(
                k not in out
                and (x["net_r"] <= 1e-8 or x["green"])
                and not (x["first"] and bank[k]["trim"])
            )
            out[k] = dict(**x, hard=net(bank[k], 19, True))
    require(out.keys() == bank.keys())
    return out


def settled(train, labels, t):
    return [
        x
        for x in train
        if x["stamp"] < t
        and x["n"] >= 15
        and x["rank"] <= 12
        and x["key"] in labels
        and labels[x["key"]]["settled"] < t
    ]


def hurdle(rows, labels):
    buckets = {0: [], 1: []}
    for r in rows:
        x = labels[r["key"]]
        buckets[x["first"]].append(max(-2.0, min(2.0, x["net_r"])))
    hit, miss = buckets[1], buckets[0]
    a, b = fmean(hit) if hit else 0.0, fmean(miss) if miss else 0.0
    ok = min(len(hit), len(miss)) >= 5 and a > 0 > b
    return {
        "hits": len(hit),
        "misses": len(miss),
        "gain": a,
        "miss": b,
        "threshold_p": -b / (a - b) if ok else None,
    }


def fit(rows, legacy, current, t):
    ready = settled(rows, current, t)
    observed = {r["key"]: current[r["key"]] for r in ready}
    past = {r["key"]: legacy[r["key"]] for r in settled(rows, legacy, t)}
    closed = {k: dict(x, dead=1 - x["green"]) for k, x in observed.items()}
    target = {k: dict(x, net_r=x["first"]) for k, x in closed.items()}
    models = {}
    for name, outcomes in (
        ("legacy", past),
        ("current", observed),
        ("closed", closed),
        ("equation", target),
    ):
        info, model = score(rows, outcomes, t)
        require(info["count"] == len(outcomes) and info["latest"] < t)
        models[name] = info, model
    groups = {
        kind: hurdle([r for r in ready if r["family"] == kind], observed)
        for kind in ("continuation", "rejection")
    }
    return models, groups


def forecast(row, fitdata):
    models, groups = fitdata
    vals = {}
    for arm, (info, fn) in models.items():
        risk, value = None, None
        allow = False
        if fn and row["n"] >= 15:
            risk, value = fn(row)
            if arm == "equation":
                value = max(0.0, min(1.0, value))
                limit = groups[row["family"]]["threshold_p"]
                same(risk, vals["closed_risk"])
                allow = limit is not None and value > limit and risk < info["base_dead"]
            else:
                allow = value > 0 and risk < info["base_dead"]
        vals[arm + "_risk"] = risk
        vals[arm + "_value"] = value
        vals[arm] = int(allow)
    vals["rescue"] = int(vals["legacy"] or (vals["closed"] and vals["equation"]))
    return vals


def predict(train, old, y, rows):
    snapshots = {}
    output = []
    for r in rows:
        t = cutoff(r["stamp"])
        if t not in snapshots:
            snapshots[t] = fit(train, old, y, t)
        z = forecast(r, snapshots[t])
        require(z["legacy"] == int(r["positive"]) and int(r["cutoff"]) == t)
        for col, tag in (("net_hat", "value"), ("risk_hat", "risk")):
            if r[col]:
                same(z["legacy_" + tag], r[col])
            else:
                require(z["legacy_" + tag] is None)
        v = {
            k: r[k]
            for k in (
                "key",
                "stamp",
                "panel",
                "market",
                "symbol",
                "rank",
                "family",
                "pattern",
                "n",
            )
        }
        output.append(dict(**v, cutoff=t, **z))
    meta = []
    for t, (models, groups) in sorted(snapshots.items()):
        for name, (info, _) in models.items():
            for kind, h in groups.items():
                meta.append(dict(arm=name, family=kind, **info, **h))
    return output, meta


def run(root, paths, dest, expected=None):
    manifest()
    rows = evidence(root)
    train, old = fitted(root / "fit")
    bank = load(paths)["halves"]
    bykey = idx(rows, "key")
    for r in train:
        k = r["key"]
        if r["rank"] > 12 or r["n"] < 15:
            continue
        require(bykey[k]["panel"] == "ny" and (k in old) == (k in bank))
        for f in FEATURES:
            same(bykey[k][f], r[f])
    y = collect(root, rows, bank)
    predictions, meta = predict(train, old, y, rows)
    dest.mkdir()
    export(dest / "calls.csv", predictions)
    export(dest / "fit.csv", meta)
    export(dest / "labels.csv", list(y.values()))
    print(len(rows), len(y), len(meta))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
