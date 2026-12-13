"""Independent regression and minute-cash checks, causality, and influence tests."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from basis_fit import evidence
from cohort_fit import ARMS
from cohort_guard import TRAILS
from cohort_study import baseline, replay, signals
from cohort_tail import extension
from compare import export, loadcsv
from context_checks import realized
from equity_check import audit
from older_study import limits
from pair_review import idx
from quota_check import stress
from quota_stream import least_pair
from room_features import FEATURES
from room_forecast import cutoff
from rotate_study import ledger, panel_data, parallel
from verify_minute import require, same


def model(train, tests, meta, table):
    t = int(meta["cutoff"])
    label = meta["label"]
    end, flag, amount = (
        ("old_end", "old_dead", "old_net")
        if label == "old"
        else ("settled", "dead", "net_r")
    )
    eligible = [
        r
        for r in train
        if int(r["stamp"]) < int(r[end]) < t
        and int(r["rank"]) <= 12
        and int(r["n"]) >= 15
        and (label != "matched" or int(r["pattern"]))
    ]
    keys = sorted(r["key"] for r in eligible)
    n = len(keys)
    require(
        n == int(meta["count"]) == len(set(keys))
        and sha256("\n".join(keys).encode()).hexdigest() == meta["digest"]
        and max([0] + [int(r[end]) for r in eligible]) == int(meta["latest"])
    )

    def vector(x):
        return np.array([float(x[f]) for f in FEATURES])

    if n >= 100:
        x = np.stack([vector(r) for r in eligible])
        mu, sd = x.mean(0), np.maximum(x.std(0), 0.1)
        z = (x - mu) / sd
        y = np.clip(
            np.array([[float(r[flag]), float(r[amount])] for r in eligible]), -2.0, 2.0
        )
        avg = y.mean(0)
        same(avg[0], meta["base_dead"])
        same(avg[1], meta["base_net"])
        dim = z.shape[1]
        w = np.linalg.lstsq(
            np.vstack([z, np.eye(dim) * np.sqrt(n) / 2]),
            np.vstack([y - avg, np.zeros((dim, 2))]),
            rcond=None,
        )[0]
        level = np.quantile((avg + z @ w)[:, 1], 0.8)
        same(level, meta["threshold"])
    for r in tests:
        require(cutoff(int(r["stamp"])) == t)
        if int(r["n"]) < 15 or n < 100:
            require(
                not r[label + "_value"]
                and not r[label + "_risk"]
                and r[label + "_cause"]
                == ("history" if int(r["n"]) < 15 else "training")
            )
        else:
            risk, forecast = avg + (vector(table[r["key"]]) - mu) / sd @ w
            risk = float(np.clip(risk, 0.0, 1.0))
            same(risk, r[label + "_risk"])
            same(forecast, r[label + "_value"])
            why = "value" if forecast <= 0 else "risk" if risk >= avg[0] else "pass"
            require(why == r[label + "_cause"])
            if label != "old":
                name = "shape" if label == "matched" else "positive"
                rank = "shape_rank" if label == "matched" else "quintile"
                require(
                    int(r[name]) == int(forecast > 0)
                    and int(r[rank]) == int(forecast >= level)
                )
    return {
        "group": meta["group"],
        "label": label,
        "cutoff": t,
        "n": n,
        "forecasts": len(tests),
    }


def refit(root, fit):
    x = idx(evidence(root / "later") + loadcsv(root / "fit" / "early.csv"), "key")
    samples = defaultdict(list)
    values = defaultdict(list)
    for r in loadcsv(fit / "training.csv"):
        src = x[r["key"]]
        require(int(src["pattern"]) == int(r["pattern"]))
        for f in FEATURES:
            same(src[f], r[f])
        samples[r["group"]].append(r)
    for r in loadcsv(fit / "calls.csv"):
        old, now = [r[a + "_cause"] == "pass" for a in ("old", "std")]
        require(
            int(r["dual"]) == int(old and now)
            and int(r["either"]) == int(old or now)
            and int(r["current"]) == int(now)
        )
        for name in ("old", "std", "matched"):
            values[r["group"], r["cutoff"], name].append(r)
    results = []
    for m in loadcsv(fit / "models.csv"):
        results.append(
            model(
                samples[m["group"]],
                values.pop((m["group"], m["cutoff"], m["label"])),
                m,
                x,
            )
        )
    require(not values)
    return results


def validate_edit(r, tape, plans):
    t, entry_t, first, end = [int(r[f]) for f in ("t", "entry_time", "first", "end")]
    d = int(r["side"])
    plan = plans[r["key"]]
    m, f = tape.prices("range", plan.symbol)
    i = m[:, 0].searchsorted(t - 60)
    require(
        entry_t <= first < t < end
        and m[i, 0] == t - 60
        and m[i, 5] > 0
        and plan.side == d
    )
    same(r["mark"], m[i, 4])
    if r["mode"] == "cohort_reversal":
        require(
            i >= 1 and m[i - 1, 0] == t - 120 and t - 120 >= first and m[i - 1, 5] > 0
        )
        if d == 1:
            require(m[i, 4] < min(m[i, 1], m[i - 1, 3]))
        else:
            require(m[i, 4] > max(m[i, 1], m[i - 1, 2]))
    anchor = m[i, 4 if r["mode"] != "cohort_bar" else 3 if d == 1 else 2]
    same(anchor, r["anchor"])
    same(r["gross"], d * (float(r["half"]) - float(r["entry"])) / 2)
    same(r["turnover"], float(r["entry"]) + float(r["half"]) / 2)
    funding = fsum(
        d * v * m[m[:, 0].searchsorted(u), 1] * (0.5 if u > first else 1.0)
        for u, v in f
        if entry_t < u < t
    )
    same(funding, r["funding"])
    reserve = 0.0
    if t % 3600 >= 2700:
        reserve = (
            plan.entry
            * 0.5
            * max(
                [0.0]
                + [
                    v * d
                    for u, v in f
                    if u % 3600 == 0 and t // 3600 - 7 <= u // 3600 <= t // 3600
                ]
            )
        )
    same(reserve, r["reserve"])
    e, b, a, h = map(
        D, (r["entry"], r["before"], r["after"], tape.meta[plan.symbol]["tickSz"])
    )
    slack = d * (D(r["anchor"]) - a)
    require(
        a % h == 0
        and h <= slack < 2 * h
        and d * (a - b) > 0
        and d * (a - D(str(plan.stop))) >= 0
    )
    require(
        D(r["gross"])
        + d * (a - e) / 2
        - D(".0019") * D(r["turnover"])
        - D(".0024") * a / 2
        - max(D(0), D(r["funding"]))
        - D(r["reserve"])
        > 0
    )


def observations(seq, s, book, tag):
    for p in seq:
        k = p.key
        row = s[k]
        bank = book.bank["halves"]
        fields = dict(
            **tag,
            **{
                q: row[q]
                for q in (
                    "key",
                    "symbol",
                    "market",
                    "family",
                    "rank",
                    "stamp",
                    "std_value",
                    "matched_value",
                    "old_value",
                    *ARMS,
                )
            },
        )
        detail = {
            "trigger": int(k in bank),
            "first": 0,
            "second": 0,
            "net": "",
            "hard": "",
            "stress": "",
            "back": "",
        }
        if k in bank:
            spec = book.tape.meta[p.symbol]
            qty = least_pair(p, spec)[0]
            a = book.quote("halves", k, qty, 14, 0)
            b = book.quote("halves", k, qty, 19, 5)
            scale = bank[k]["unit"] * qty * float(spec["ctVal"])
            same(a.net / scale, realized(bank[k], 14, False))
            same(b.net / scale, realized(bank[k], 19, True))
            risk = stress(p, spec, qty)
            same(scale / risk, row["ratio"])
            detail.update(
                first=int(bool(a.info["first"])),
                second=a.info["second"],
                net=a.net / scale,
                hard=b.net / scale,
                stress=a.net / risk,
                back=a.info["giveback"] / scale,
            )
        yield dict(**fields, **detail)


def omit(seq, tx):
    yield "all", "all", set()
    best = sorted((k for k in tx if tx[k]["net"] > 0), key=lambda k: (-tx[k]["net"], k))
    if len(best) >= 2:
        yield "pair", "top2", set(best[:2])
    for k in sorted(tx):
        yield "signal", k, {k}
    for symbol in sorted({x["symbol"] for x in tx.values()}):
        yield "symbol", symbol, {p.key for p in seq if p.symbol == symbol}


def dates(db, book, seq, s, t, arm, orig, logs):
    stamps = sorted({x["stamp"] for x in logs})
    for last in stamps:
        part = [p for p in seq if p.end <= last]
        prefix, short = replay(db, book, part, s, t, "main", arm)
        require(short == [r for r in logs if r["stamp"] <= last])
        for c, y in orig.items():
            require(prefix[c].bids == {k: v for k, v in y.bids.items() if v[0] <= last})
    return len(stamps)


def work(root, fit, group, panel):
    db, folder = panel_data(root, group, panel)
    seq, s = signals(db, loadcsv(fit / "calls.csv"), group, panel)
    out = defaultdict(list)
    tag = {"group": group, "panel": panel}
    with StudyTape(folder) as tape:
        book = ledger(root, db, tape, group)
        out["opportunities"].extend(observations(seq, s, book, tag))
        if panel != "ny" or group not in ("aligned", "aligned_more", "original"):
            return dict(out)
        for pool in ("primary", "recent"):
            start = limits(group, pool)[0]
            for arm in ("base", *ARMS):
                if arm == "base":
                    orig = baseline(db, book, seq, s, start)
                else:
                    orig, log = replay(db, book, seq, s, start, "main", arm)
                    n = dates(db, book, seq, s, start, arm, orig, log)
                    out["prefix"].append(
                        dict(**tag, pool=pool, arm=arm, stamps=n, plans=len(log))
                    )
                if group != "aligned" and arm not in ("shape", "quintile"):
                    continue
                for kind, name, removed in omit(seq, orig[14, 0].tx):
                    part = [p for p in seq if p.key not in removed]
                    runs = (
                        baseline(db, book, part, s, start)
                        if arm == "base"
                        else replay(db, book, part, s, start, "main", arm)[0]
                    )
                    for c, r in runs.items():
                        require(r.bids.keys().isdisjoint(removed))
                        out["deletion"].append(
                            dict(
                                **tag,
                                pool=pool,
                                arm=arm,
                                kind=kind,
                                label=name,
                                fee=c[0],
                                extra=c[1],
                                **r.v,
                            )
                        )
    return dict(out)


def audit_books(root, study, tails):
    with (
        StudyTape(root / "early") as early,
        StudyTape(root / "later") as late,
        StudyTape(root / "later" / "fresh") as fresh,
    ):

        def tapes(r):
            return (
                early
                if r["group"] == "history"
                else fresh
                if r["panel"] == "fresh"
                else late
            )

        left = audit(study, tapes, {})
        right = audit(tails, tapes, {})
        plans = {}
        for r in loadcsv(tails / "locks.csv"):
            where = r["group"], r["panel"]
            if where not in plans:
                plans[where] = panel_data(root, *where)[0].plans
            require(r["mode"] in TRAILS)
            validate_edit(r, tapes(r), plans[where])

    def identity(x):
        return tuple(
            x[f] for f in ("group", "panel", "pool", "arm", "start", "fee", "extra")
        )

    ref = {
        identity(x): x for x in loadcsv(study / "accounts.csv") if x["mode"] == "main"
    }
    seen = set()
    for r in loadcsv(tails / "accounts.csv"):
        k = identity(r)
        require((k, r["mode"]) not in seen and r["mode"] in TRAILS)
        seen.add((k, r["mode"]))
        x = ref[k]
        for a, b in [("old", "net"), ("old_back", "giveback"), ("old_dd", "dd")]:
            same(r[a], x[b])
        same(float(r["net"]) - float(r["shift"]), x["net"])
    require(len(seen) == len(TRAILS) * len(ref))
    return left + right


def run(root, fit, study, tails, dest, expected=None):
    extension()
    models = refit(root, fit)
    print(len(models), "independent fits", flush=True)
    marks = audit_books(root, study, tails)
    print(len(marks), "cash and minute path checks", flush=True)
    parallel(root, fit, dest, work)
    export(dest / "refit.csv", models)
    export(dest / "marks.csv", marks)
    if expected:
        require(inventory(expected) == inventory(dest))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
