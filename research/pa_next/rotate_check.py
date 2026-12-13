"""PA63: truncated streams, deletions, incremental cost and fixed-path exposure checks."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from itertools import groupby
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from equity_check import audit, key
from minute import unit
from older_review import pnl, stats
from older_study import limits
from quota_check import stress
from room_forecast import cutoff
from rotate_stream import MODES, manifest, reference, universe
from rotate_stream import run as simulate
from rotate_study import ledger, panel_data, parallel
from verify_minute import require, same


def inspect(log, db, meta, flags, arm):
    # Independent history from emitted decisions. Never use future fills.
    prior = None
    n = 0
    for t, chunk in groupby(log, key=lambda x: x["stamp"]):
        rows = list(chunk)
        if prior and cutoff(prior["stamp"]) != cutoff(t):
            prior = None
        core = [x for x in rows if x["rank"] <= 12]
        side = [x for x in rows if x["rank"] > 12]
        require(side == sorted(side, key=lambda x: (-x["value"], x["rank"], x["key"])))
        require(sum(x["qty"] > 0 for x in side) <= 1)
        for x in rows:
            k = x["key"]
            p = db.plans[k]
            spec = meta[p.symbol]
            signal = flags[k]
            require(p.end == t and x["rank"] == int(signal["rank"]))
            require((x["qty"] > 0) == (x["why"] == "ok"))
            require(x["prev"] == (prior["key"] if prior else ""))
            same(x["benchmark"], prior["value"] if prior else 0)
            same(x["prior_time"], prior["stamp"] if prior else 0)
            h = D(str(x["pair"])) / 2
            lot = D(spec["lotSz"])
            require(h % lot == 0 and h >= D(spec["minSz"]) > h - lot)
            loss = stress(p, spec, x["pair"])
            same(x["need"], loss)
            same(
                x["value"],
                float(signal["standard_value"])
                * unit(p)
                * float(spec["ctVal"])
                * x["pair"]
                / loss,
            )
            if x["rank"] <= 12 or not x["qty"]:
                continue
            n += 1
            same(x["qty"], x["pair"])
            require(
                arm != "base"
                and not core
                and not x["held"]
                and not x["mixed"]
                and loss <= x["room"] + 1e-10
            )
            if arm != "merge":
                require(x["balance"] > 500)
            if arm in ("after", "vote", "upgrade"):
                require(prior and prior["stamp"] < t)
            if arm in ("vote", "upgrade"):
                require(
                    x["agrees"]
                    and int(signal["both"])
                    and float(signal["both_value"]) > 0
                )
            if arm == "upgrade":
                require(x["value"] > prior["value"])
        if core:
            options = [
                x for x in core if x["need"] > x["room"] + 1e-10 and x["held"] < 5
            ]
            prior = (
                None
                if not options or any(x["qty"] for x in core)
                else min(options, key=lambda x: (-x["value"], x["rank"], x["key"]))
            )
        if any(x["qty"] for x in side):
            prior = None
    return n


def prefix(db, book, primary, seq, scores, start, base, whole):
    stamps = sorted({p.end for p in seq})
    for t in stamps:
        small = [p for p in seq if p.end <= t]
        ref = reference(db, book, [p for p in primary if p.end <= t], scores, start)
        for c, v in base.items():
            require(ref[c].bids == {k: b for k, b in v.bids.items() if b[0] <= t})
        for a, (r, log) in whole.items():
            short, rows = simulate(db, book, small, scores, start, ref, a)
            require(rows == [x for x in log if x["stamp"] <= t])
            for c, v in r.items():
                require(short[c].bids == {k: b for k, b in v.bids.items() if b[0] <= t})
    return len(stamps)


def exclusions(db, tx):
    yield "all", "all", set()
    best = sorted(
        (k for k, v in tx.items() if v["net"] > 0), key=lambda k: (-tx[k]["net"], k)
    )
    if len(best) > 1:
        yield "pair", "top2", set(best[:2])
    for k in sorted(tx):
        yield "trade", k, {k}
    for s in sorted({db.plans[k].symbol for k in tx}):
        yield "symbol", s, {p.key for p in db.plans.values() if p.symbol == s}


def worker(root, fit, group, panel):
    db, src = panel_data(root, group, panel)
    flags = loadcsv(fit / "calls.csv")
    primary, plans, scores = universe(db, flags, group, panel)
    detail = {
        r["key"]: r
        for r in flags
        if r["group"] == group
        and r["panel"] in (("ny", "extra") if panel == "shared" else (panel,))
    }
    t = limits(group, "primary")[0]
    seq = [p for p in plans if p.end >= t]
    out = defaultdict(list)
    with StudyTape(src) as tape:
        book = ledger(root, db, tape, group)
        base = reference(db, book, primary, scores, t)
        full = {a: simulate(db, book, seq, scores, t, base, a) for a in MODES}
        steps = prefix(db, book, primary, seq, scores, t, base, full)
        for a, (r, log) in full.items():
            n = inspect(log, db, tape.meta, detail, a)
            out["clock"].append(
                {
                    "group": group,
                    "panel": panel,
                    "arm": a,
                    "steps": steps,
                    "rows": len(log),
                    "standby": n,
                }
            )
        if (
            panel == "ny"
            and group in ("aligned", "original", "aligned_more", "extend")
            or panel == "shared"
        ):
            for kind, label, omit in exclusions(db, full["upgrade"][0][14, 0].tx):
                ref = reference(
                    db, book, [p for p in primary if p.key not in omit], scores, t
                )
                cut = [p for p in seq if p.key not in omit]
                for a in ("base", "upgrade"):
                    runs, log = simulate(db, book, cut, scores, t, ref, a)
                    inspect(log, db, tape.meta, detail, a)
                    for c, r in runs.items():
                        require(omit.isdisjoint(r.bids))
                        b = ref[c]
                        more = sum(
                            y["net"] < min(0.0, b.tx.get(k, {}).get("net", 0.0)) - 1e-8
                            for k, y in r.tx.items()
                        )
                        out["deletion"].append(
                            dict(
                                group=group,
                                panel=panel,
                                arm=a,
                                kind=kind,
                                label=label,
                                fee=c[0],
                                extra=c[1],
                                added=len(r.tx.keys() - b.tx.keys()),
                                shift=r.v["net"] - b.v["net"],
                                larger=more,
                                **r.v,
                            )
                        )
    return dict(out)


def tick_cost(row, spec):
    values = [D(v) for v in (row["qty"], spec["ctVal"], spec["tickSz"])]
    if any(not v.is_finite() or v <= 0 for v in values):
        raise ValueError("bad lot or tick")
    return float(values[0] * values[1] * values[2])


def friction(r, tape):
    tick = tick_cost(r, tape.meta[r["symbol"]])
    value = float(r["net"])
    return dict(
        **r, tick=tick, net1=value - tick, net2=value - 2 * tick, buffer=value / tick
    )


def enlarge(r, tx, tape, m):
    # Repeat the same execution, no extra admission, no reinvestment of profits.
    if type(m) is not int or m < 1:
        raise ValueError("bad scale")
    events = defaultdict(list)
    risk = []
    ns = []
    for x in tx:
        for t, d in pnl(x, tape).items():
            events[t].append(m * d)
        risk.append(m * float(x["stress"]))
        ns.append(
            m
            * float(x["qty"])
            * float(x["entry"])
            * float(tape.meta[x["symbol"]]["ctVal"])
        )
    net, draw = stats(events, 0, max(events, default=0))
    same(net, m * float(r["net"]))
    same(draw, m * float(r["draw"]))
    return dict(
        **{a: r[a] for a in ("group", "panel", "pool", "arm", "fee", "extra")},
        multiple=m,
        n=len(tx),
        net=net,
        pct=net / 5,
        draw=draw,
        back=m * fsum(float(x["back"]) for x in tx),
        debit=m * fsum(min(0.0, float(x["net"])) for x in tx),
        max_loss=max(risk, default=0.0),
        over=sum(v > 1.25 + 1e-10 for v in risk),
        max_notional=max(ns, default=0.0),
    )


def run(root, fit, study, dest, expected=None):
    manifest()
    parallel(root, fit, dest, worker)
    with (
        StudyTape(root / "early") as early,
        StudyTape(root / "later") as later,
        StudyTape(root / "later" / "fresh") as fresh,
    ):

        def tapes(r):
            return (
                early
                if r["group"] == "history"
                else fresh
                if r["panel"] == "fresh"
                else later
            )

        rows = audit(study, tapes, {})
        trades = defaultdict(list)
        ticks = []
        for x in loadcsv(study / "trades.csv"):
            trades[key(x)].append(x)
            if int(x["rank"]) > 12:
                ticks.append(friction(x, tapes(x)))
        size = [
            enlarge(r, trades[key(r)], tapes(r), m) for r in rows for m in (1, 2, 5, 10)
        ]
        export(dest / "marks.csv", rows)
        export(dest / "ticks.csv", ticks)
        export(dest / "size.csv", size)
        print(
            len(rows),
            "ledgers",
            len(ticks),
            "cost tests",
            len(size),
            "size tests",
            flush=True,
        )
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
