"""Post-hoc concentration, deletion replay and simultaneous PA48 + PA52 quantity ceilings."""

import json
import sys
from copy import copy
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from analog_study import account
from attempt_run import inventory
from balance_study import StudyTape
from chain_check import verify_positions
from chain_study import iso
from compare import export, loadcsv
from context_checks import realized
from opening_paths import read
from pair_review import idx, pick
from probe_study import COSTS
from protect_study import cap_request
from recent_inputs import END, SHIFT
from room_mixed import combine
from room_transfer import ORIGINS
from step_paths import frozen
from step_study import eligible
from verify_minute import require, same


def simulate(db, tape, seq, entries, fee, start, caps=()):
    ctx = copy(db)
    ctx.caps = {}
    for p in seq:
        if p.end < start:
            continue
        limit = db.caps[p.key]
        for ceiling in caps:
            if not limit:
                break
            limit = cap_request(p, limit, ceiling.get(p.key))
        ctx.caps[p.key] = limit
    view = SimpleNamespace(seq=seq, entries=entries, pending=db.pending, rank=None)
    fills, bids, _, _, money, ledger = account(ctx, tape, view, fee, start)
    _, nav, peaks, risk = verify_positions(
        fills, entries, tape, db.series, fee, ledger, bounds=(start, END)
    )
    placed = {r["key"]: (r["signal"], r["margin"], r["qty"]) for r in bids}
    require(len(placed) == len(bids))
    for cap in caps:
        require(
            all(
                k in cap and t == cap[k][0] and m <= cap[k][1] and q <= cap[k][2]
                for k, (t, m, q) in placed.items()
            )
        )
    net = {x["key"]: x["net"] for x in fills}
    require(len(net) == len(fills))
    same(nav[-1] - 500, fsum(net.values()))
    best = sorted(net, key=net.get, reverse=True)
    return (
        net,
        placed,
        {
            "n": len(fills),
            "orders": len(placed),
            "net": fsum(net.values()),
            "no_best": fsum(net[k] for k in best[1:]),
            "no_top2": fsum(net[k] for k in best[2:]),
            "stress": fsum(realized(entries[x["key"]], fee) * x["risk"] for x in fills),
            "nav_back": max(nav) - nav[-1],
            "cash_back": money["back"],
            "giveback": fsum(max(x["peak"] - max(x["net"], 0), 0) for x in peaks),
            "dd_cash": risk["dd_cash"],
            "flips": risk["positive_to_loss"],
        },
    )


def examine(
    root,
    paths,
    books,
    dest,
    expected=None,
    *,
    filename="paths53.json",
    variants=("runner", "step_both", "step_cover", "step_follow"),
):
    frozen()
    dest.mkdir()
    db = read(root / "pa48" / "combined")
    arms = json.loads((paths / "combined" / filename).read_text())
    arms["runner"] = db.events["runner"]
    flags = idx(loadcsv(root / "first" / "combined" / "signals52.csv"), "key")
    wide = eligible(flags, "selected", "primary", ORIGINS[0])
    narrow = eligible(flags, "both", "primary", ORIGINS[0])
    original = [p for k, p in db.plans.items() if k in wide]
    selected = [p for k, p in db.plans.items() if k in narrow]
    saved = loadcsv(books / "combined" / "both" / "primary" / "starts.csv")
    results = []
    tests = []
    with TemporaryDirectory() as tmp:
        combine(root / "pa48" / "source", root / "pa48" / "transfer", Path(tmp))
        with StudyTape(Path(tmp)) as tape:
            for fee in COSTS:
                for t in ORIGINS:
                    base, cap48, _ = simulate(
                        db, tape, original, arms["runner"], fee, t
                    )
                    _, cap52, _ = simulate(db, tape, selected, arms["runner"], fee, t)
                    for arm in variants:
                        tag = {"variant": arm, "fee": fee, "start": iso(t)}
                        for style, caps in (("solo", ()), ("dual", (cap48, cap52))):
                            net, _bids, stats = simulate(
                                db, tape, selected, arms[arm], fee, t, caps
                            )
                            if style == "solo":
                                (row,) = pick(saved, ledger=style, **tag)
                                for k in (
                                    "n",
                                    "net",
                                    "stress",
                                    "dd_cash",
                                    "orders",
                                    "giveback",
                                ):
                                    same(row[k], stats[k])
                                if t == ORIGINS[0]:
                                    ranked = sorted(net, key=net.get, reverse=True)
                                    require(len(ranked) >= 2)
                                    groups = [("one", {k}) for k in ranked] + [
                                        ("two", set(ranked[:2]))
                                    ]
                                    for case, omit in groups:
                                        new, _, alt = simulate(
                                            db,
                                            tape,
                                            [p for p in selected if p.key not in omit],
                                            arms[arm],
                                            fee,
                                            t,
                                        )
                                        require(not omit.intersection(new))
                                        tests.append(
                                            dict(
                                                **tag,
                                                case=case,
                                                omit=" ".join(sorted(omit)),
                                                fixed=fsum(
                                                    x
                                                    for k, x in net.items()
                                                    if k not in omit
                                                ),
                                                added=len(new.keys() - net.keys()),
                                                **alt,
                                            )
                                        )
                            results.append(
                                dict(
                                    **tag,
                                    ledger=style,
                                    **stats,
                                    recent=sum(db.plans[k].end >= SHIFT for k in net),
                                    pre_recent=fsum(
                                        x
                                        for k, x in net.items()
                                        if db.plans[k].end < SHIFT
                                    ),
                                    earlier_worse=sum(
                                        x < min(0, base.get(k, 0)) - 1e-8
                                        for k, x in net.items()
                                    ),
                                )
                            )
    export(dest / "concentration.csv", results)
    export(dest / "omissions.csv", tests)
    print(len(results), len(tests), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    examine(*map(Path, sys.argv[1:]))
