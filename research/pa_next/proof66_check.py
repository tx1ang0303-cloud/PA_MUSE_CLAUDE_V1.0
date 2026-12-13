"""Independent event-order check, paired cash reconciliation, and deletion replays."""

import json
import sys
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal as D
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from cohort_check import omit, validate_edit
from compare import export, loadcsv
from cushion_panel import at
from equity_check import audit, check_level, key
from ladder65_geometry import SOURCE
from ladder65_study import load_data
from older_study import limits
from proof66_batch import batch, books
from proof66_entry import METHODS, decide, manifest
from proof66_study import paired, reference
from verify_minute import require, same


def oracle(p, tick, x, method):
    """Compare ranks of independent event times using decimal prices."""
    d = p.side
    direction = D(d)
    h = D(str(tick))
    mark = D(str(p.entry))
    a = D(str(p.stop)) * d
    b = D(str(p.partial)) * d
    # Positive and negative sides round in opposite directions.
    raw = D(str(p.entry * (1 + p.side * 0.0005)))
    quote = (raw / h).to_integral_value(
        rounding="ROUND_FLOOR" if d == 1 else "ROUND_CEILING"
    ) * h
    threshold = (quote * (10000 + 19 * d) / (h * (10000 - 24 * d))).to_integral_value(
        rounding="ROUND_CEILING" if d == 1 else "ROUND_FLOOR"
    ) * h
    y = [
        (
            i,
            *[
                D(str(u)) * d
                for u in (r[1], r[2 if d > 0 else 3], r[3 if d > 0 else 2], r[4])
            ],
        )
        for i, r in enumerate(x)
        if r[5] > 0
    ]

    def ts(i):
        return p.end + 60 * i if i < 15 else 0

    touched = next((i for i, o, f, l, c in y if f >= d * mark), 15)
    breach = next((i for i, o, f, l, c in y if l <= a), 15)
    spent = next((i for i, o, f, l, c in y if f >= b), 15)
    reach = min(breach, spent)
    if touched >= reach or any(i == touched and o > d * quote for i, o, f, l, c in y):
        return 0, 0, 0
    hitset = {
        i
        for i, o, f, l, c in y
        if touched <= i < reach
        and (c > d * mark if method == "close" else c >= direction * threshold)
    }
    decision = min([i for i in hitset if method != "twice" or i - 1 in hitset] + [15])
    if decision == 15:
        return 0, 0, 0
    confirmed = ts(decision) + 60
    if method == "reclaim":
        reset = next(
            (
                i
                for i, o, f, l, c in y
                if decision < i < reach and l <= d * mark - h and c <= d * mark
            ),
            15,
        )
        if reset == 15:
            return confirmed, 0, 0
        arm = ts(reset) + 60
        candidates = [
            (i, o) for i, o, f, l, c in y if reset < i <= reach and f >= d * mark
        ]
        if not candidates or candidates[0][1] > d * quote:
            return confirmed, arm, 0
        return confirmed, arm, ts(candidates[0][0])
    arm = confirmed + int(method == "lag") * 60
    if reach < 15 and ts(reach) < arm:
        return confirmed, arm, 0
    touches = [
        i
        for i, o, f, l, c in y
        if ts(i) >= arm and i <= reach and o < b and l <= d * mark - h
    ]
    return confirmed, arm, ts(min(touches + [15]))


def entries(root, scores, projected, pending, shared):
    orders = defaultdict(dict)
    for r in loadcsv(pending / "pending.csv"):
        require(r["method"] not in orders[r["key"]])
        orders[r["key"]][r["method"]] = r
    log = defaultdict(list)
    for dest in (pending, shared):
        for part in ("early", "tail"):
            for x in loadcsv(dest / (part + ".csv")):
                log[x["source"], part].append(x)
    summary = []
    for group, panel, name in SOURCE:
        db, folder, seq, _s, _m = load_data(root, (scores, projected), group, panel)
        data = json.loads((pending / f"{name}.json").read_bytes())
        checks = placed = filled = 0
        with StudyTape(folder) as tape:
            for p in seq:
                tests = orders.pop(p.key)
                k = p.key
                require(set(tests) == set(METHODS))
                tick = float(tape.meta[p.symbol]["tickSz"])
                z = tape.prices("range", p.symbol)[0]
                bars = at(z, p.end, p.expiry)
                events = data[k]["events"]
                for method, r in tests.items():
                    i = (int(r["resolved"]) - p.end) // 60
                    require(1 <= i <= 15 and r["source"] == name)
                    rec = decide(p, tick, method, bars[:i], owner="system")
                    require(all(str(value) == r[f] for f, value in asdict(rec).items()))
                    actual = oracle(p, tick, bars, method)
                    require((rec.confirmed, rec.armed, rec.hit) == actual)
                    require((method in events) == bool(rec.hit))
                    placed += int(
                        0 < rec.armed < p.expiry and rec.armed < int(r["resolved"])
                    )
                    if rec.hit:
                        target = events[method]
                        require(
                            rec.hit == target["entry_time"]
                            and rec.armed >= rec.confirmed > p.end
                            and rec.hit < p.expiry
                        )
                        same(
                            target["entry"],
                            r["collar"] if method == "reclaim" else p.entry,
                        )
                        require(rec.hit > events["now"]["entry_time"])
                        filled += 1
                    checks += 1
            before = log.pop((name, "early"), [])
            for x in before:
                p = db.plans[x["key"]]
                check_level(x, p, tape)
                if x["style"] == "turn":
                    t = int(x["time"])
                    y = at(tape.prices("range", p.symbol)[0], t - 60, t)
                    _, o, h, l, c, _ = y[0]
                    require(p.side * (c - o) <= 0 or p.side * (2 * c - h - l) <= 1e-9)
            after = log.pop((name, "tail"), [])
            for x in after:
                validate_edit(x, tape, db.plans)
        summary.append(
            {
                "source": name,
                "plans": len(seq),
                "tests": checks,
                "placed": placed,
                "filled": filled,
                "early": len(before),
                "tail": len(after),
            }
        )
    require(not orders and not log)
    return summary


def accounts(root, dest, kind):
    with (
        StudyTape(root / "early") as first,
        StudyTape(root / "later") as normal,
        StudyTape(root / "later" / "fresh") as fresh,
    ):

        def tapes(r):
            return (
                first
                if r["group"] == "history"
                else fresh
                if r["panel"] == "fresh"
                else normal
            )

        result = audit(dest, tapes, {})
    rows = defaultdict(dict)
    for r in loadcsv(dest / "trades.csv"):
        rows[key(r)][r["key"]] = r
    for r in result:
        ids = key(r)
        original = rows[(*ids[:-1], "now")]
        current = rows[ids]
        r["stage"] = kind
        if kind == "paired":
            require(current.keys() <= original.keys())
            for k, h in current.items():
                old = original[k]
                require(
                    D(h["qty"]) <= D(old["qty"])
                    and int(h["entry_time"]) >= int(old["entry_time"])
                    and int(h["side"]) * (D(h["entry"]) - D(old["entry"])) <= 0
                )
        r["worse"] = sum(
            float(x["net"]) < min(0.0, float(original.get(k, {}).get("net", 0))) - 1e-8
            for k, x in current.items()
        )
        r["back"] = fsum(
            max(0.0, float(x["back"]) - float(original.get(k, {}).get("back", 0)))
            for k, x in current.items()
        )
    expected = {key(r): r for r in result}
    require(len(expected) == len(result))
    for r in loadcsv(dest / "accounts.csv"):
        if key(r) not in expected:
            continue
        q = expected.pop(key(r))
        same(q["net"], r["net"])
        same(q["worse"], r["larger"])
        same(q["back"], r["more_back"])
    require(not expected)
    return result


def influence(root, scores, projected, pending):
    db, folder, seq, s, m = load_data(root, (scores, projected), "aligned", "ny")
    effects = []
    with StudyTape(folder) as tape:
        paid = books(db, seq, "aligned", "ny", tape, pending)
        orig = paid["now"][1]
        for pool in ("primary", "recent"):
            stamp = limits("aligned", pool)[0]
            for arm in ("quintile", "main"):
                for style in ("paid", "paid_guard"):
                    d, b = paid[style]

                    def simulate(removed, arm=arm, stamp=stamp, d=d, b=b):
                        part = [
                            p
                            for p in seq
                            if p.key not in removed
                            and p.end >= stamp
                            and int(s[p.key]["rank"]) <= 12
                        ]
                        if arm == "main":
                            return batch(d, b, part, stamp)[0]
                        ref = reference(db, orig, part, s, m, stamp, arm, None)[0]
                        return paired(d, b, part, stamp, ref, arm)

                    full = simulate(set())
                    for kind, name, removed in omit(seq, full[14, 0].tx):
                        runs = full if not removed else simulate(removed)
                        for c, r in runs.items():
                            require(r.bids.keys().isdisjoint(removed))
                            effects.append(
                                dict(
                                    arm=arm,
                                    pool=pool,
                                    mode=style,
                                    fee=c[0],
                                    extra=c[1],
                                    kind=kind,
                                    label=name,
                                    **r.v,
                                )
                            )
    return effects


def run(root, scores, projected, pending, study, shared, dest, expected=None):
    manifest()
    rows = entries(root, scores, projected, pending, shared)
    print(rows, flush=True)
    paireddata = accounts(root, study, "paired")
    multi = accounts(root, shared, "multi")
    print(len(paireddata), len(multi), "ledgers", flush=True)
    cases = influence(root, scores, projected, pending)
    match = {
        (r["arm"], r["pool"], r["mode"], r["fee"], r["extra"]): r
        for r in paireddata + multi
        if r["group"] == "aligned"
        and r["arm"] in ("main", "quintile")
        and r["mode"] in ("paid", "paid_guard")
    }
    for z in cases:
        if z["kind"] == "all":
            a = match.pop(
                (z["arm"], z["pool"], z["mode"], str(z["fee"]), str(z["extra"]))
            )
            same(a["net"], z["net"])
            same(a["draw"], z["dd"])
    require(not match)
    dest.mkdir()
    export(dest / "entries.csv", rows)
    export(dest / "audit.csv", paireddata + multi)
    export(dest / "sensitivity.csv", cases)
    print(len(cases), "influence checks", flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
