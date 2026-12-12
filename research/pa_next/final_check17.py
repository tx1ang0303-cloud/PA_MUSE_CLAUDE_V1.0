"""Locked D transfer. The ranking and exit candidate are selected before looking at D."""

import json
from functools import lru_cache

from archive import HERE, utc
from channel import monday
from compare import export, loadcsv
from floor_probe import readplan
from minute import walk
from queue_probe import paired
from stage_inputs import config, one, parse
from stage_rank import Record, train
from stage_study import load, portfolio, specs, vector
from swing_study import history, minute_slice
from verify_minute import require


def setup(args):
    meta = specs()
    hold = json.loads((HERE / "final_holdout.json").read_text())
    require(len(hold) == 44 and not set(hold) & set(meta))
    meta.update(hold)
    items = []
    for s, r in hold.items():
        m = {"1": "crypto", "3": "stock"}[r["instCategory"]]
        if m == "crypto":
            items.append((2025, s, m, True, args.hold25, r, True))
        items.append((2026, s, m, True, args.hold26, r, True))
    return meta, hold, items


def confirm(args):
    out = args.confirm
    out.mkdir()
    meta, hold, items = setup(args)
    cache = {(y, s): folder for y, s, _, _, folder, _, _ in config(args) + items}
    rows, events = load(args.dest)
    old = {
        r["key"]: int(r["swing_score"]) for r in loadcsv(args.study / "decisions.csv")
    }
    records = []
    for r in rows:
        if not int(r["reserved"]) and r["key"] in events["swing"]:
            e = events["swing"][r["key"]]
            records.append(
                Record(
                    e["key"],
                    e["market"],
                    e["signal"],
                    e["exit_end"],
                    False,
                    vector(r),
                    e["stress_r"],
                    e["missing"],
                )
            )
    additional = []
    for item in items:
        additional.extend(one(item, features_only=True)[0])
    export(out / "holdout.csv", additional)
    rows.extend(additional)
    rows.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    models = {}
    admitted = []
    checks = []
    for r in rows:
        year = int(r["year"])
        if year < 2025 or int(r["end"]) < utc(f"{year}-02-01") // 1000:
            continue
        p = readplan(r)
        k = monday(p.end), p.market
        if k not in models:
            models[k] = train(records, *k, "swing")
        pred, se, graded = (
            models[k].predict(p, vector(r)) if models[k] else (None, None, None)
        )
        grade = graded.grade if graded else 0
        if p.symbol not in hold:
            require(old[p.key] == grade)
        checks.append(
            dict(
                key=p.key,
                signal=p.end,
                market=p.market,
                asof=k[0],
                holdout=int(p.symbol in hold),
                swing_avg=pred,
                swing_se=se,
                swing_score=grade,
            )
        )
        if grade:
            admitted.append((year, r, p))
    require(len(checks) == len({r["key"] for r in checks}))
    export(out / "decisions.csv", checks)

    @lru_cache(maxsize=24)
    def prices(y, s):
        a, _, f = history(cache[y, s], s)
        return a, f

    results = {}
    for year in (2025, 2026):
        paths = {}
        caps = {}
        seq = []
        for y, r, p in admitted:
            if year != y:
                continue
            seq.append(p)
            caps[p.key] = float(r["volume_cap"])
            a, f = prices(y, p.symbol)
            e = walk(
                p,
                float(r["partial"]),
                float(meta[p.symbol]["tickSz"]),
                minute_slice(a, p.end),
                f,
                "swing",
                owner="system",
                order="capped",
                hours=72,
                funding_guard=True,
                premise=float(r["edge"]),
                stage_rule="ladder",
            )
            if e:
                e.update(
                    family=r["family"],
                    reserved=int(r["reserved"]),
                    fresh=int(p.symbol in hold),
                    turnover=float(a[a[:, 0].searchsorted(e["entry_time"]), 5]),
                )
                paths[p.key] = e
        for cohort in ("control", "isolated", "full"):
            label = f"{year}_{cohort}"
            chosen = [
                p
                for p in seq
                if cohort == "full" or (p.symbol in hold) == (cohort == "isolated")
            ]
            info, rows = portfolio(
                out, year, label, chosen, paths, meta, caps, "batch", cohort
            )
            if cohort == "control":
                ref = loadcsv(args.output / f"{year}_room_ladder.csv")
                actual = loadcsv(out / (label + ".csv"))
                require(len(ref) == len(actual))
                for a, b in zip(ref, actual, strict=True):
                    require(all(a[k] == b[k] for k in a if k != "fresh"))
            results[label] = info
        export(
            out / f"{year}_arrivals.csv",
            [paired(seq, meta, paths, caps, i) for i in range(64)],
        )
    (out / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    confirm(parse(probe=True, holdout=True))
