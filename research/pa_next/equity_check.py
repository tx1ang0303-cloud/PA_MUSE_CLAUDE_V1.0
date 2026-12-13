"""Independent cutoff, ridge, realized cash and simulated stop audit for PA62."""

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
from chain_study import iso
from clock_study import joint
from compare import export, loadcsv
from equity_paths import extension
from older_archive import RIGHT
from older_review import pnl, stats
from opening_paths import read
from pair_review import idx
from recent_inputs import END, SHIFT
from room_features import FEATURES
from room_forecast import cutoff
from room_transfer import ORIGINS
from verify_minute import require, same


def refit(source, meta, tests, features):
    t = int(meta["cutoff"])
    arm = meta["arm"]
    left = t - 31536000 if arm in ("annual", "both") else 0
    rows = [
        x
        for x in source
        if left <= int(x["stamp"]) < int(x["settled"]) < t
        and int(x["n"]) >= 15
        and 1 <= int(x["rank"]) <= 12
    ]
    keys = sorted(x["key"] for x in rows)
    n = len(rows)
    require(
        n == int(meta["count"]) == len(set(keys))
        and sha256(chr(10).join(keys).encode()).hexdigest() == meta["digest"]
    )
    require(max([0] + [int(r["settled"]) for r in rows]) == int(meta["latest"]))

    def vector(r):
        return [float(r[f]) for f in FEATURES]

    if n >= 100:
        a = np.array([vector(x) for x in rows])
        mu = a.mean(0)
        sigma = np.maximum(0.1, a.std(0))
        target = "net_r" if arm in ("stress", "both") else "base"
        y = np.array([[float(x["dead"]), float(x[target])] for x in rows])
        avg = y.mean(0)
        same(avg[0], meta["base_dead"])
        same(avg[1], meta["base_net"])
        # Use augmented least squares, independent from the normal equations.
        A = np.vstack(((a - mu) / sigma, np.eye(len(mu)) * np.sqrt(n) / 2))
        B = np.vstack((y - avg, np.zeros((len(mu), 2))))
        weights = np.linalg.lstsq(A, B, rcond=None)[0]
    for r in tests:
        require(t == cutoff(int(r["stamp"])))
        if n < 100 or int(r["n"]) < 15:
            require(not r[arm + "_risk"] and not r[arm + "_value"] and not int(r[arm]))
            continue
        z = vector(features[r["key"]])
        risk, value = avg + (z - mu) / sigma @ weights
        risk = float(np.clip(risk, 0, 1))
        same(risk, r[arm + "_risk"])
        same(value, r[arm + "_value"])
        require(int(r[arm]) == int(value > 0 and risk < avg[0]))
    return len(tests)


def training(root, fit, plans):
    rows = loadcsv(fit / "calls.csv")
    tests = defaultdict(list)
    for x in rows:
        tests[x["group"], int(x["cutoff"])].append(x)
    train = defaultdict(list)
    features = idx(
        evidence(root / "later") + loadcsv(root / "fit" / "early.csv"), "key"
    )
    source = idx(loadcsv(root / "later" / "fit" / "evidence.csv"), "key")
    ranks = []
    for x in loadcsv(fit / "training.csv"):
        k = x["key"]
        plan = plans[k]
        p = plan.entry
        d = plan.side
        stop = plan.stop
        hedge = stop - d * p * 0.02
        open_px = p * (1 + d * 0.0005)
        paid = d * (open_px - hedge) + 0.0019 * (open_px + hedge)
        normal = stop - d * p * 0.001
        unit = d * (p - normal) + 0.0014 * (p + normal)
        same(paid, x["risk"])
        same(unit / paid, x["ratio"])
        same(unit / paid * float(x["base"]), x["net_r"])
        require(
            plan.end == int(x["stamp"]) and int(x["n"]) >= 15 and int(x["rank"]) <= 12
        )
        # PA48 controls used a different contemporaneous universe. Validate both ranks.
        old_rank = x["group"] in ("extend", "original") and plan.end >= RIGHT
        same(x["rank"], (source if old_rank else features)[k]["rank"])
        if x["group"] == "original":
            ranks.append(
                {
                    "key": k,
                    "stamp": plan.end,
                    "settled": x["settled"],
                    "source": x["rank"],
                    "combined": features[k]["rank"],
                }
            )
        for key in (*FEATURES, "n"):
            same(x[key], features[k][key])
        train[x["group"]].append(x)
    n = 0
    for m in loadcsv(fit / "models.csv"):
        n += refit(train[m["group"]], m, tests[m["group"], int(m["cutoff"])], features)
    require(n == 4 * len(rows))
    original = idx(
        [r for r in rows if r["group"] == "original" and r["panel"] == "ny"], "key"
    )
    aligned = idx([r for r in rows if r["group"] == "aligned"], "key")
    matched = []
    for r in rows:
        if r["group"] not in ("extend", "aligned_more"):
            continue
        x = (original if r["group"] == "extend" else aligned)[r["key"]]
        after = int(x["cutoff"]) >= RIGHT + 31536000
        if after:
            for f in ("annual", "both"):
                for tail in ("", "_value", "_risk", "_cause"):
                    require(r[f + tail] == x[f + tail])
        if int(x["pattern"]) and int(x["rank"]) <= 12 and int(x["stamp"]) >= ORIGINS[0]:
            matched.append(
                dict(
                    group=x["group"],
                    key=r["key"],
                    stamp=r["stamp"],
                    after=int(after),
                    **{
                        arm: int(x[arm] != r[arm])
                        for arm in (
                            "prior",
                            "standard",
                            "stress",
                            "annual",
                            "both",
                            "veto",
                        )
                    },
                )
            )
    return matched, ranks


def check_level(r, plan, tape):
    d = int(r["side"])
    begin = int(r["begin"])
    stamp = int(r["time"])
    require(
        plan.side == d
        and begin < stamp < int(r["end"])
        and stamp % 60 == 0
        and (r["mode"] != "equity_mid" or r["armed"] == "half")
    )
    for col in ("first", "trim"):
        require(not int(r[col]) or int(r[col]) >= stamp)
    m, f = tape.prices("range", plan.symbol)
    a = m[slice(*m[:, 0].searchsorted([begin, stamp]))]
    require(np.array_equal(a[:, 0], np.arange(begin, stamp, 60)) and a[-1, 5] > 0)
    same(a[-1, 4], r["mark"])
    start = min(begin - 1, stamp // 3600 * 3600 - 7 * 3600)
    hist = f[slice(*f[:, 0].searchsorted([max(plan.end - 28800, start), stamp]))]
    cost = fsum(d * rate * a[int(t - begin) // 60, 1] for t, rate in hist if t > begin)
    same(cost, r["funding"])
    reserve = 0.0
    if stamp % 3600 >= 2700:
        reserve = plan.entry * max(
            [0.0]
            + [
                d * v
                for t, v in hist
                if stamp // 3600 - 7 <= t // 3600 <= stamp // 3600 and t % 3600 == 0
            ]
        )
    same(reserve, r["reserve"])
    e, b, c, x = map(D, [r["entry"], r["before"], r["mark"], r["after"]])
    h = D(str(tape.meta[plan.symbol]["tickSz"]))
    require(x % h == 0 and d * (x - b) > 0 and d * (c - x) >= h)

    def net(px):
        return (
            d * (px - e)
            - D(".0019") * e
            - D(".0024") * px
            - max(D(0), D(r["funding"]))
            - D(r["reserve"])
        )

    require(net(c) > 0 and net(x - d * h) < net(c) / 2 <= net(x))


def key(r):
    return tuple(r[f] for f in ("group", "panel", "pool", "arm", "fee", "extra")) + (
        r.get("mode", "base"),
    )


def audit(study, tapes, controls):
    fills = defaultdict(list)
    for r in loadcsv(study / "trades.csv"):
        fills[key(r)].append(r)
    rows = []
    seen = set()
    for r in loadcsv(study / "accounts.csv"):
        k = key(r)
        require(
            (k, r["start"]) not in seen
            and int(r["slots"]) <= 5
            and float(r["single"]) <= 0.002500001
            and float(r["total"]) <= 0.012500001
        )
        seen.add((k, r["start"]))
        first = (
            "2023-01-01"
            if r["group"] == "history"
            else iso(SHIFT if r["pool"] == "recent" else ORIGINS[0])
        )
        if first != r["start"]:
            continue
        if k in controls:
            control = controls.pop(k)
            for field in (
                "orders",
                "n",
                "net",
                "giveback",
                "debit",
                "dd",
                "slots",
                "stock",
                "first",
                "second",
                "flips",
            ):
                same(r[field], control[field])
        trades = fills.pop(k, [])
        require(len(trades) == int(r["n"]) == len({x["key"] for x in trades}))
        events = defaultdict(list)
        for x in trades:
            for t, delta in pnl(x, tapes(r)).items():
                events[t].append(delta)
        net, draw = stats(events, 0, END)
        same(net, r["net"])
        same(draw, r["dd"])
        same(fsum(float(x["back"]) for x in trades), r["giveback"])
        same(fsum(min(0.0, float(x["net"])) for x in trades), r["debit"])
        same(sum(int(x["first"]) > 0 for x in trades), r["first"])
        same(sum(int(x["second"]) for x in trades), r["second"])
        winners = sorted([max(0.0, float(x["net"])) for x in trades], reverse=True)
        rows.append(
            dict(
                zip(
                    ("group", "panel", "pool", "arm", "fee", "extra", "mode"),
                    k,
                    strict=True,
                ),
                net=net,
                draw=draw,
                n=len(trades),
                without_best=net - fsum(winners[:1]),
                without_two=net - fsum(winners[:2]),
                first=r["first"],
                second=r["second"],
                trim=sum(int(x["trim"]) > 0 for x in trades),
                crypto=fsum(float(x["net"]) for x in trades if x["market"] == "crypto"),
                stock=fsum(float(x["net"]) for x in trades if x["market"] == "stock"),
                recent=stats(events, SHIFT, END)[0],
            )
        )
    require(not fills and not controls)
    return rows


def admission(main, fit, study, tape):
    from basis_study import accounts
    from equity_study import select
    from quota_check import check_state, stress
    from quota_stream import stream
    from quota_study import requests
    from runner_ledger import Valuation, cycle
    from runner_paths import load

    t = ORIGINS[0]
    db = read(main / "ny")
    seq, flags = select(loadcsv(fit / "calls.csv"), db, "aligned", "ny", "primary")
    legacy = [p for p in seq if p.end >= t and int(flags[p.key]["legacy"])]
    book = Valuation(tape, load(main.parent / "bank"))
    caps = requests(cycle(db, book, legacy, "halves", t, "original"))
    exact = accounts(db, book, legacy, t)[1]
    snapshot = stream(db, book, legacy, t, caps)
    check_state(db, book, snapshot)
    require(all(r.bids == snapshot.bids for r in exact.values()))
    bykey = idx(snapshot.rows, "key")
    paths = idx(
        [
            x
            for x in loadcsv(study / "trace.csv")
            if x["panel"] == "ny"
            and x["group"] == "aligned"
            and x["pool"] == "primary"
            and x["arm"] == "prior"
        ],
        "key",
    )
    selected = []
    for p in legacy:
        if not int(flags[p.key]["prior"]):
            continue
        r = bykey[p.key]
        y = paths.pop(p.key)
        risk = stress(p, tape.meta[p.symbol], r["pair"])
        same(risk, r["pair_risk"])
        require(not int(y["ordered"]) or p.key in snapshot.bids)
        selected.append(
            {
                "key": p.key,
                "market": p.market,
                "symbol": p.symbol,
                "stamp": p.end,
                "pair": r["pair"],
                "risk": risk,
                "available": r["slack"],
                "each": r["each"],
                "ceiling": r["ceiling"],
                "parent_qty": r["qty"],
                "ordered": y["ordered"],
                "filled": y["entered"],
                "shortfall": max(0, risk - r["slack"]),
            }
        )
    require(not paths)
    return selected


def run(root, fit, study, path, dest, expected=None):
    extension()
    main = root / "later"
    plans = (
        read(root / "earlypath").plans
        | joint(main, main / "extra").plans
        | read(main / "fresh").plans
    )
    matched, ranks = training(root, fit, plans)
    controls = {
        key(dict(r, group=r["case"], panel="ny")): r
        for r in loadcsv(root / "checked" / "accounts.csv")
        if r["arm"] in ("prior", "bounded")
        and r["case"] in ("original", "extend", "history")
    }
    require(len(controls) == 96)
    locks = loadcsv(path / "locks.csv")
    with (
        StudyTape(main) as late,
        StudyTape(root / "early") as early,
        StudyTape(main / "fresh") as fresh,
    ):

        def tape(r):
            return (
                early
                if r["group"] == "history"
                else fresh
                if r["panel"] == "fresh"
                else late
            )

        capacity = admission(main, fit, study, late)
        for r in locks:
            check_level(r, plans[r["key"]], tape(r))
        rows = audit(study, tape, controls) + audit(path, tape, {})
    # One early panel without a recent restart, seven later panels with three pools.
    require(
        len(rows) == (2 + 7 * 3) * (7 + 3 * 2) * 6
        and len({key(r) for r in rows}) == len(rows)
    )
    print(len(rows), len(matched), len(locks), sum(int(x["n"]) for x in rows))
    dest.mkdir()
    export(dest / "verified.csv", rows)
    export(dest / "history.csv", matched)
    export(dest / "ranks.csv", ranks)
    export(dest / "capacity.csv", capacity)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
