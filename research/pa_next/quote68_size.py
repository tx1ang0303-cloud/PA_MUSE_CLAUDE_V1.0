"""Paper exercise. One 100- or 200-contract request, never aggregate multiple entries."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from cash67_engine import Charges, Clock, decide, simulate
from cash67_study import record
from chain_study import iso
from compare import export, loadcsv
from ladder65_study import load_data
from older_study import limits
from proof66_batch import books
from quota_check import stress
from quota_stream import CASES, Balance
from quote68_price import manifest
from quote68_study import PANELS
from runner_ledger import account
from verify_minute import require, same

SIZES = (100, 200)


def lot(plan, spec, n):
    if type(n) is not int or n not in SIZES:
        raise ValueError("unsupported size")
    face, step, low = [D(spec[k]) for k in ("ctVal", "lotSz", "minSz")]
    if not all(x.is_finite() and x > 0 for x in (face, step, low)):
        raise ValueError("invalid spec")
    half = D(n) / 2
    amount = D(n) * face * D(str(plan.entry))
    return half >= low and half % step == 0, float(amount), float(amount * D("1.001"))


def fixed(db, book, seq, t, case, n):
    meta = book.tape.meta
    requests = {}
    for p in seq:
        ok, _, value = lot(p, meta[p.symbol], n)
        if ok:
            requests[p.key] = (p.end, value, n)
    pricing = Charges(db, book, case, "steady")
    flow = Clock(db, pricing)
    bal = Balance()
    bids = {}
    rows = []
    for stamp, items in groupby(seq, key=lambda p: p.end):
        held, live = flow.step(stamp, bal)
        chosen, sizes, trace = decide(
            stamp,
            list(items),
            held,
            live,
            meta,
            db.guards,
            db.caps,
            bal,
            "capped",
            requests,
        )
        for x in chosen:
            k = x.key
            q, risk, value = sizes[k]
            require(0 < q <= n)
            if q == n:
                require(k not in bids)
                bids[k] = (stamp, value, q)
                flow.issue(x, q, risk, value)
        for r in trace:
            if r["key"] not in requests:
                r["why"] = "grid"
            elif 0 < r["qty"] < n:
                r.update(qty=0.0, risk=0.0, why="smaller")
            require(r["qty"] in (0, n))
        rows.extend(trace)
    flow.step(max([t, flow.clock, *flow.events, *flow.updates]) + 60, bal)
    r = account(
        db,
        pricing,
        [p for p in seq if p.key in bids],
        "halves",
        *case,
        t,
        "first_gain",
        bids,
    )
    require(bids == r.bids and flow.fills == {k: x["qty"] for k, x in r.tx.items()})
    same(r.v["net"], bal.cash - 500)
    return r, SimpleNamespace(rows=rows)


def exercise(out, tag, db, book, part, base, ref, case, bounds):
    t = bounds[0]
    ledger = {}
    for n in SIZES:
        r, trace = fixed(db, book, part, t, case, n)
        record(out, tag, db, book, r, trace, base, str(n), t, bounds, [t], 0)
        ledger[n] = r, {x["key"]: x for x in trace.rows}
    if case != (14, 0):
        return
    for x in ref.rows:
        k = x["key"]
        p = db.plans[k]
        spec = book.tape.meta[p.symbol]
        for n in SIZES:
            result, rows = ledger[n]
            z = rows[k]
            ok, nominal, reserve = lot(p, spec, n)
            loss = stress(p, spec, n)
            cap = 500 * 0.0025
            require(
                not z["qty"]
                or (ok and reserve <= db.caps[k] + 1e-8 and loss <= z["each"] + 1e-8)
            )
            # Independent price arithmetic without using pressure-normalized returns.
            e = p.entry * (1 + p.side * 0.0005)
            stop = p.stop - 0.02 * p.entry * p.side
            same(loss, (abs(stop - e) + (stop + e) * 0.0019) * float(spec["ctVal"]) * n)
            out["requests"].append(
                dict(
                    **tag,
                    stamp=p.end,
                    date=iso(p.end),
                    key=k,
                    symbol=p.symbol,
                    market=p.market,
                    side=p.side,
                    entry=p.entry,
                    stop=p.stop,
                    face=spec["ctVal"],
                    lot=spec["lotSz"],
                    min_size=spec["minSz"],
                    n=n,
                    grid=int(ok),
                    notional=nominal,
                    pressure=loss,
                    blank=int(ok and loss <= cap),
                    base_cash=x["balance"],
                    base_each=x["each"],
                    base_qty=x["qty"],
                    base_fill=int(k in base.tx),
                    fixed_each=z["each"],
                    allowed=int(k in result.bids),
                    fill=int(k in result.tx),
                    reason=z["why"],
                    signal=db.pending[k].reason,
                    net=result.tx[k]["net"] if k in result.tx else None,
                )
            )
    for k, instrument in book.tape.meta.items():
        if (
            tag["group"] != "aligned"
            or tag["pool"] != "primary"
            or tag["arm"] != "main"
        ):
            continue
        out["universe"].append(
            {
                "symbol": k,
                "market": instrument["market"],
                "face": instrument["ctVal"],
                "min_size": instrument["minSz"],
                "lot": instrument["lotSz"],
                "trials": sum(p.symbol == k for p in part),
            }
        )


def run(root, scores, paths, signals, study, dest, expected=None):
    manifest()
    out = defaultdict(list)
    parent = {x["uid"]: x for x in loadcsv(study / "accounts.csv")}
    for group, panel in PANELS:
        db, folder, seq, s, _ = load_data(root, (scores, paths), group, panel)
        with StudyTape(folder) as tape:
            v, b = books(db, seq, group, panel, tape, signals)["paid_guard"]
            for pool in ("primary",) if group == "history" else ("primary", "recent"):
                bounds = limits(group, pool)
                for n in (12, 24):
                    arm = "main" if n == 12 else "wide"
                    part = [
                        p
                        for p in seq
                        if p.end >= bounds[0] and int(s[p.key]["rank"]) <= n
                    ]
                    for case in CASES:
                        tag = {
                            "group": group,
                            "panel": panel,
                            "pool": pool,
                            "arm": arm,
                            "mode": "paid_guard",
                            "fee": case[0],
                            "extra": case[1],
                        }
                        r, state = simulate(v, b, part, bounds[0], case, "bridge")
                        uid = ":".join(
                            (
                                group,
                                panel,
                                arm,
                                pool,
                                "paid_guard",
                                str(case[0]),
                                str(case[1]),
                                iso(bounds[0]),
                                "raw",
                            )
                        )
                        for field, value in r.v.items():
                            same(value, parent[uid][field])
                        exercise(out, tag, v, b, part, r, state, case, bounds)
        print(group, panel, flush=True)
    require(len(out["accounts"]) == 216 and len(out["universe"]) == 191)
    dest.mkdir()
    for name, rows in sorted(out.items()):
        export(dest / (name + ".csv"), rows)
        print(name, len(rows))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
