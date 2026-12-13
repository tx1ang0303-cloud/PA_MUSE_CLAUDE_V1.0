"""Independent review: settlement prefixes, minute cash and exact trade sizes."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from older_fit import CLEAN
from recent_inputs import END, SHIFT
from room_forecast import cutoff
from room_transfer import fitted
from verify_minute import require, same


def part(r):
    return tuple(r[k] for k in ("case", "pool", "arm", "fee", "extra"))


def prefix(train, labels, t):
    keys = sorted(
        r["key"]
        for r in train
        if int(r["stamp"]) < t
        and int(r["rank"]) <= 12
        and int(r["n"]) >= 15
        and r["key"] in labels
        and int(labels[r["key"]]["settled"]) < t
    )
    return (
        len(keys),
        max((int(labels[k]["settled"]) for k in keys), default=0),
        sha256(chr(10).join(keys).encode()).hexdigest(),
    )


def check_fit(fit, late, bank):
    import json

    early = loadcsv(fit / "early.csv")
    original, old = fitted(late / "fit")
    pure = [r for r in early if int(r["stamp"]) >= CLEAN]
    before = {
        m: {r["key"]: r for r in loadcsv(fit / (m + ".csv"))}
        for m in ("legacy", "closed")
    }
    table = json.loads((bank / "bank.json").read_text())
    after = {
        "legacy": old,
        "closed": {k: {"settled": v["halves"]["exit_end"]} for k, v in table.items()},
    }
    models = {}
    for row in loadcsv(fit / "models.csv"):
        case, m, t = row["case"], row["model"], int(row["cutoff"])
        inputs = {
            "history": early,
            "actual": pure,
            "original": original,
            "extend": early + original,
            "exact": pure + original,
        }[case]
        n, j, h = prefix(inputs, before[m] | after[m], t)
        require(
            n == int(row["count"])
            and j == int(row["latest"])
            and j < t
            and h == row["digest"]
        )
        require((case, m, t) not in models)
        models[case, m, t] = n
    seen = set()
    for r in loadcsv(fit / "calls.csv"):
        t = int(r["cutoff"])
        require(t == cutoff(int(r["stamp"])) and (r["case"], r["key"]) not in seen)
        seen.add((r["case"], r["key"]))
        for m, f in [("legacy", "count"), ("closed", "count2")]:
            require(models[r["case"], m, t] == int(r[f]))
            if int(r[f]) < 100 or int(r["n"]) < 15:
                require(not int(r[m]))
    return len(models), len(seen)


def pnl(r, tape):
    sym = r["symbol"]
    d = int(r["side"])
    a, b = int(r["entry_time"]), int(r["exit_end"])
    z, f = tape.prices("range", sym)
    spec = tape.meta[sym]
    half = D(r["qty"]) / 2
    require(half >= D(spec["minSz"]) and half % D(spec["lotSz"]) == 0)
    same(D(r["next_qty"]) - 2 * half, 2 * D(spec["lotSz"]))
    same(D(r["next_stress"]) * 2 * half, D(r["stress"]) * D(r["next_qty"]))
    q = float(2 * half * D(spec["ctVal"]))
    p = float(r["entry"])
    fee = float(r["fee"]) / 10000
    extra = float(r["extra"]) / 10000
    stops = ("stop", "gap_stop", "crossed_guard")
    t, u = int(r["first"]), int(r["trim"])
    require(
        not (t and u)
        and d in (-1, 1)
        and d * (float(r["stop"]) - float(r["original"])) >= 0
    )
    require(not (t or u) or a <= (t or u) < b)
    data = z[slice(*z[:, 0].searchsorted([a, b]))]
    require(np.array_equal(data[:, 0], np.arange(a, b, 60)))
    costs = {int(at): rate for at, rate in f if a < at < b}
    cash = -q * fee * p
    high = value = 0.0
    path = {}
    for stamp, o, _, _, close, _ in data:
        if stamp in costs:
            cash -= q * d * o * costs[stamp]
        if stamp == (t or u):
            x = float(r["first_px"] if t else r["trim_px"])
            q /= 2
            cash += q * (d * (x - p) - fee * x)
        if stamp == b - 60:
            x = float(r["final"])
            cash += q * (
                d * (x - p) - x * (fee + (extra if r["reason"] in stops else 0))
            )
            q = 0
        mark = cash + q * (d * (close - p) - fee * close)
        high = max(high, mark)
        path[int(stamp) + 60] = mark - value
        value = mark
    same(value, r["net"])
    same(high, r["peak"])
    same(high - max(0.0, value), r["back"])
    return path


def stats(path, start, end):
    ledger = peak = draw = 0.0
    for t, vals in sorted(path.items()):
        if start < t <= end:
            ledger += fsum(vals)
            peak = max(ledger, peak)
            draw = max(draw, peak - ledger)
    return ledger, draw


def run(early, late, bank, fit, study, dest, expected=None):
    models, calls = check_fit(fit, late, bank)
    tx = defaultdict(list)
    for r in loadcsv(study / "trades.csv"):
        tx[part(r)].append(r)
    controls = {
        part(dict(r, case="original")): r for r in loadcsv(late / "control60.csv")
    }
    rows = []
    seen = set()
    with StudyTape(early) as prev, StudyTape(late) as current:
        for r in loadcsv(study / "accounts.csv"):
            key = part(r)
            require(key not in seen and int(r["slots"]) <= 5)
            seen.add(key)
            if r["case"] == "original":
                ref = controls.pop(key)
                for name in (
                    "n",
                    "orders",
                    "slots",
                    "net",
                    "dd",
                    "debit",
                    "worst",
                    "first",
                    "second",
                    "giveback",
                    "stock",
                    "single",
                    "total",
                    "flips",
                    "breaches",
                ):
                    same(r[name], ref[name])
            fills = tx.pop(key, [])
            require(len({x["key"] for x in fills}) == len(fills) == int(r["n"]))
            tape = prev if r["case"] in ("history", "actual") else current
            events = defaultdict(list)
            for x in fills:
                for t, v in pnl(x, tape).items():
                    events[t].append(v)
            net, dd = stats(events, 0, END)
            same(net, r["net"])
            same(dd, r["dd"])
            same(fsum(float(x["back"]) for x in fills), r["giveback"])
            same(fsum(min(0.0, float(x["net"])) for x in fills), r["debit"])
            late_net, late_dd = stats(events, SHIFT, END)
            winners = sorted((max(0.0, float(x["net"])) for x in fills), reverse=True)
            rows.append(
                dict(
                    zip(("case", "pool", "arm", "fee", "extra"), key, strict=True),
                    n=len(fills),
                    net=net,
                    dd=dd,
                    last91=late_net,
                    last91_dd=late_dd,
                    without_best=net - fsum(winners[:1]),
                    without_top2=net - fsum(winners[:2]),
                    crypto=fsum(
                        float(x["net"]) for x in fills if x["market"] == "crypto"
                    ),
                    stock=fsum(
                        float(x["net"]) for x in fills if x["market"] == "stock"
                    ),
                    trim=sum(bool(int(x["trim"])) for x in fills),
                    profit=sum(float(x["net"]) > 0 for x in fills),
                    loss=sum(float(x["net"]) < 0 for x in fills),
                )
            )
    require(not tx and not controls and len(rows) == 234)
    dest.mkdir()
    export(dest / "checked.csv", rows)
    print(models, calls, len(rows))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
