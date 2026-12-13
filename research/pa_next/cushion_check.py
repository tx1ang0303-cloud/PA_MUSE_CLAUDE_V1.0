"""Recreate signed price floors independently and check trade-time execution."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_CEILING
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from cushion_study import (
    BASE,
    POLICIES,
    TRIAL,
    groups,
    manifest,
    material,
    readpaths,
    scenarios,
)
from legs_inputs import rates
from opening_paths import read
from pair_review import idx, pick
from regime_study import replay
from route_review import attribution, independent
from slice_guard import Reference
from slice_review import check_path
from step_review import checks
from step_study import origin
from verify_minute import require, same


def series(p, row, b, tape):
    a, f = tape.prices("range", p.symbol)
    stream = Reference(p.key)
    pay = rates(f, p.end)
    require(
        replay(
            p,
            row,
            tape.meta,
            set(),
            a,
            pay,
            rule="reserve",
            overlay="staged",
            not_before=p.end,
            wait_minutes=15,
            take_bounce=True,
            trial="fade_mid",
            trace=stream,
        )
        == b
    )
    birth, done = b["entry_time"], b["exit_end"]
    bars = a[slice(*a[:, 0].searchsorted([birth, done]))]
    tick = D(str(tape.meta[p.symbol]["tickSz"]))
    d = p.side
    cash = {int(t): float(r) for t, r in pay}
    sale = b["first"] or b["trim"]
    E = d * D(str(b["entry"]))
    armed = False
    paid = 0.0
    rows = []

    def ceil(y):
        return (y / tick).to_integral_value(rounding=ROUND_CEILING) * tick

    for i, (t, op, hi, lo, close, vol) in enumerate(bars[:-1]):
        t = int(t)
        if t > birth:
            paid += d * op * cash.get(t, 0.0) * (0.5 if sale and t > sale else 1.0)
        if not vol:
            continue
        stamp = t + 60
        partial = bool(sale and t >= sale)
        Q = 0.5 if partial else 1.0
        hour = stamp // 3600 * 3600
        rate = (
            max([0.0] + [d * cash.get(hour - j * 3600, 0.0) for j in range(8)])
            if stamp - hour >= 2700
            else 0.0
        )
        debt = (max(D(0), D(str(paid))) + D(str(Q * p.entry * rate))) / D(str(Q))
        C = d * D(str(close))
        normal = ceil((E * (1 + d * D(".0014")) + debt) / (1 - d * D(".0014")))
        cost = ceil((E * (1 + d * D(".0014")) + debt) / (1 - d * D(".0019")))
        stress = ceil((E * (1 + d * D(".0019")) + debt) / (1 - d * D(".0024")))
        if not partial and C >= normal + tick and 2 * C >= E + d * D(str(p.partial)):
            armed = True
        cont = (
            i >= 2
            and bars[i - 1, 5] > 0
            and bars[i - 1, 0] + 60 == t
            and d * (close - op) > 0
            and d * (close - bars[i - 1, 2 if d == 1 else 3]) > 0
        )
        tail = (
            ceil((C + stress) / 2)
            if partial and b["first"] and cont and C >= stress + tick
            else None
        )
        rows.append(
            (
                stamp,
                d * stream.closed[stamp],
                armed,
                partial,
                cont,
                C - tick,
                cost,
                stress,
                tail,
            )
        )
    return bars, rows


def validate(p, b, e, tape, label, bars, rows):
    check_path(e, b, p, tape, label)
    end = e["exit_end"]
    d = p.side
    raised = -float("inf")
    moves = []
    confirmed = 0
    for stamp, ref, active, partial, cont, maxpx, cost, stress, tail in rows:
        if stamp >= end:
            break
        if partial:
            if tail is None or label not in ("cushion_confirm", "cushion_tail"):
                continue
            why, level = "tail", tail
        elif not active:
            continue
        elif label == "cushion_stress":
            why, level = "stress", stress
        else:
            if label == "cushion_confirm":
                if cont and not confirmed:
                    confirmed = stamp
                if not confirmed:
                    continue
            why, level = "cost", cost
        if level <= maxpx and d * level > 0 and float(level) > max(raised, ref):
            moves.append([stamp, why, d * max(ref, raised), d * float(level)])
            raised = float(level)
    require(e["confirmed56"] == confirmed and e["upgrades"] == moves)
    require(
        end <= b["exit_end"]
        and e["first"] in (0, b["first"])
        and e["trim"] in (0, b["trim"])
    )
    final = (end - e["entry_time"]) // 60 - 1
    for stamp, _, _, level in moves:
        # Only real trades can penetrate an active stop.
        z = bars[(stamp - e["entry_time"]) // 60 : final]
        require(np.all(d * z[z[:, 5] > 0, 3 if d == 1 else 2] > d * level))
    changed = end < b["exit_end"] or abs(e["net_r"] - b["net_r"]) > 1e-8
    if changed:
        require(moves and bars[final, 5] > 0 and e["reason"] in ("stop", "gap_stop"))
        same(d * e["stop"], raised)
        require(d * bars[final, 3 if d == 1 else 2] <= raised)
        same(d * e["final_px"], min(raised, d * bars[final, 1]))
    return {
        "variant": label,
        "key": p.key,
        "n": len(moves),
        "tail": sum(x[1] == "tail" for x in moves),
        "changed": int(changed),
        "gap": int(changed and e["reason"] == "gap_stop"),
        "first_time": moves[0][0] if moves else 0,
        "last_level": moves[-1][3] if moves else 0,
    }


def reconcile(old, tables):
    for name, key, fields in [
        (
            "trades",
            "key",
            "entry_time entry exit_end stop first trim final_px net peak stress qty",
        ),
        (
            "accounts",
            "fee",
            "plans orders n net dd_cash worst first second giveback positive_to_loss positive_starts extra_stop",
        ),
        (
            "starts",
            "start",
            "orders n net dd_cash stress giveback positive_to_loss slots max_single max_total back nav_back",
        ),
    ]:
        saved = loadcsv(old / (name + ".csv"))
        for label in ("turn_mid", "turn_mix", "turn_safe", "turn_only", "step_follow"):
            for fee in (7, 14, 19):
                tags = {"variant": label, "ledger": "solo", "fee": fee}
                a = idx(pick(saved, **tags), key)
                b = idx(pick(tables[name], **tags), key)
                require(a.keys() == b.keys())
                for k in a:
                    for f in fields.split():
                        same(a[k][f], b[k][f])


def audit(name, src, prior, out, origins, flags, features, run):
    out.mkdir()
    db = read(prior)
    inputs = idx(loadcsv(features / "structure.csv"), "key")
    require(inputs.keys() == db.plans.keys())
    bank = readpaths(run)
    result = defaultdict(list)
    with StudyTape(src) as tape:
        for k, b in bank[BASE].items():
            p = db.plans[k]
            bars, rows = series(p, db.table[k], b, tape)
            for arm in POLICIES:
                try:
                    result["paths"].append(
                        validate(p, b, bank[arm][k], tape, arm, bars, rows)
                    )
                except Exception as ex:
                    raise AssertionError(
                        (name, k, arm, bank[arm][k]["upgrades"][:4])
                    ) from ex
    for scope, pools in groups(name):
        for pool in pools:
            starts, _ = origin(scope, pool, origins)
            chosen = independent(inputs, scope, pool, starts[0])
            lookup = {
                v: chosen[v if v == "step_follow" else "turn_only"] for v in TRIAL
            }
            tables = {
                p.stem: loadcsv(p) for p in sorted((run / scope / pool).glob("*.csv"))
            }
            if not lookup[BASE]:
                tables.setdefault("trades", [])
                tables.setdefault("effects", [])
            if name != "fresh":
                reconcile(features / scope / pool, tables)
            tag = {"scope": scope, "sample": pool}
            result["gates"].extend(
                dict(**tag, **x)
                for x in checks(
                    tables,
                    bank,
                    pool,
                    starts,
                    inputs,
                    scope,
                    controls=BASE,
                    experiments=scenarios,
                    admission=lookup,
                )
            )
            for r in tables["accounts"]:
                label = r["variant"]
                fee = int(r["fee"])
                meta = {"variant": label, "ledger": r["ledger"], "fee": fee}
                base = idx(
                    pick(tables["trades"], variant=BASE, ledger="solo", fee=fee), "key"
                )
                tx = pick(tables["trades"], **meta)
                same(r["extra_stop"], fsum(float(x["stress"]) for x in tx))
                same(
                    r["giveback"],
                    fsum(
                        max(0, float(x["peak"]) - max(0, float(x["net"]))) for x in tx
                    ),
                )
                for x in tx:
                    k = x["key"]
                    event = bank[label][k]
                    item = attribution(x, event, base, inputs[k], fee)
                    extra = float(x["slip"])
                    same(item["net"] - extra, x["stress"])
                    result["orders"].append(
                        dict(
                            **tag,
                            **meta,
                            **item,
                            qty=x["qty"],
                            stop=x["stop"],
                            fill=x["final_px"],
                            reason=x["reason"],
                            upgrades=len(event.get("upgrades", [])),
                            new_loss_5=int(float(x["stress"]) < 0 <= item["net"]),
                            headroom_bp=5 * item["net"] / extra
                            if extra > 0 and item["net"] >= 0
                            else "",
                        )
                    )
    for key, rows in result.items():
        export(out / (key + ".csv"), rows)
    print(
        name,
        len(result["paths"]),
        len(result["orders"]),
        len(result["gates"]),
        sum(r["passed"] for r in result["gates"]),
        flush=True,
    )


def run(root, fresh, books, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=5) as workers:
        jobs = [
            workers.submit(audit, *args, books / args[0])
            for args in material(root, fresh, dest, Path(tmp))
        ]
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
