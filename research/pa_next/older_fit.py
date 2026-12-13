"""PA61 cross-period check. Refit PA59 without importing any future labels."""

import sys
from pathlib import Path
from types import SimpleNamespace

from archive import utc
from attempt_run import inventory
from balance_study import StudyTape
from basis_fit import collect, evidence, fit, forecast, predict
from compare import export
from older_archive import RIGHT, sessions
from opening_paths import read
from pair_review import idx
from probe_signal import feature_rows
from quota_stream import manifest
from room_features import FEATURES, extract
from room_forecast import cutoff, realized
from room_transfer import fitted
from route_signal import extract as context
from route_signal import routes
from runner_paths import load
from step_paths import simulate
from verify_minute import require, same

CLEAN = utc("2023-11-01") // 1000


def features(db, src, tape):
    base = extract(src, tape, db, dates=sessions())
    prefix = {}
    for k, p in db.plans.items():
        m, _ = tape.prices("range", p.symbol)
        prefix[k] = m[slice(*m[:, 0].searchsorted([p.end - 2700, p.end - 900]))]
    stats = idx(feature_rows(tape, db, set()), "key")
    pattern = idx(context(db, src, tape, prefix, stats), "key")
    for r in base:
        s = pattern[r["key"]]
        require(
            r["history_end"] < r["stamp"]
            and r["family"] == s["family"]
            and r["rank"] == s["rank"]
            and r["stamp"] < RIGHT
        )
        r.update(panel="ny", pattern=int(routes(s, raw=True)["turn_only"]))
    return base


def halves(db, tape):
    out = {}
    for k, e in db.events["runner"].items():
        p = db.plans[k]
        x = simulate(p, db.table[k], tape, "cushion_cost")
        require(
            x
            and not x["missing"]
            and x["entry_time"] == e["entry_time"]
            and x["exit_end"] <= RIGHT
        )
        require(p.side * (x["stop"] - p.stop) >= 0)
        out[k] = x
    return out


def earlier(db, src):
    with StudyTape(src) as tape:
        rows = features(db, src, tape)
        old = realized(db, tape)
        bank = halves(db, tape)
        current = realized(SimpleNamespace(events={"runner": bank}), tape)
    return rows, old, current


def calls(case, train, old, now, targets):
    snapshots = {}
    decisions = []
    require(len(idx(train, "key")) == len(train))
    for r in targets:
        t = cutoff(r["stamp"])
        if t not in snapshots:
            snapshots[t] = fit(train, old, now, t)
        bundle = snapshots[t]
        score = forecast(r, bundle)
        record = {
            f: r[f]
            for f in (
                "key",
                "stamp",
                "rank",
                "market",
                "symbol",
                "family",
                "pattern",
                "n",
                "panel",
            )
        }
        a, b = (bundle[0][s][0] for s in ("legacy", "closed"))
        require(max(a["latest"], b["latest"]) < t <= r["stamp"])
        decisions.append(
            dict(
                case=case,
                **record,
                cutoff=t,
                count=a["count"],
                count2=b["count"],
                **score,
            )
        )
    meta = []
    for t, (models, _) in sorted(snapshots.items()):
        for model in ("legacy", "closed"):
            d = models[model][0]
            meta.append(dict(case=case, model=model, **d))
    return decisions, meta


def run(src, path, root, bank, dest, expected=None):
    manifest()
    rows, old, now = earlier(read(path), src)
    pure = [r for r in rows if r["stamp"] >= CLEAN]
    late, labels = fitted(root / "fit")
    require(max(r["stamp"] for r in rows) < RIGHT <= min(r["stamp"] for r in late))
    targets = [r for r in evidence(root) if r["panel"] == "ny"]
    z = load(bank)["halves"]
    keys = idx(targets, "key")
    for r in late:
        if r["rank"] <= 12 and r["n"] >= 15:
            k = r["key"]
            require(k in keys and (k in labels) == (k in z))
            for f in FEATURES:
                same(r[f], keys[k][f])
    real = collect(root, targets, {k: v for k, v in z.items() if k in keys})
    control = idx(predict(late, labels, real, targets)[0], "key")
    require(
        old.keys() == now.keys()
        and not old.keys() & labels.keys()
        and not now.keys() & real.keys()
    )
    flags = []
    models = []
    for case, training, before, after, test in (
        ("history", rows, old, now, rows),
        ("actual", pure, old, now, pure),
        ("original", late, labels, real, targets),
        ("extend", rows + late, old | labels, now | real, targets),
        ("exact", pure + late, old | labels, now | real, targets),
    ):
        calls_, models_ = calls(case, training, before, after, test)
        if case == "original":
            for r in calls_:
                for k in ("closed", "legacy", "pattern", "rank", "stamp"):
                    same(r[k], control[r["key"]][k])
        flags.extend(calls_)
        models.extend(models_)
        print(
            case,
            len(calls_),
            sum(
                r["pattern"] and r["legacy"] and r["closed"] and r["rank"] <= 12
                for r in calls_
            ),
        )
    dest.mkdir()
    for file, table in (
        ("early", rows),
        ("legacy", list(old.values())),
        ("closed", list(now.values())),
        ("calls", flags),
        ("models", models),
    ):
        export(dest / (file + ".csv"), table)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
