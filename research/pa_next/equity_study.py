"""PA62. Each arm gets a separate 500 USDT replay, never a summed portfolio."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import accounts, bound, compare, source
from chain_study import iso
from compare import export, loadcsv
from equity_fit import FACTOR, manifest
from older_fit import halves
from older_study import limits, next_pair, segments
from opening_paths import read
from probe_study import windows
from quota_check import check_state, stress
from quota_study import trial
from runner_ledger import Valuation
from runner_paths import load
from verify_minute import require, same

JOBS = (
    ("history", "ny"),
    ("original", "ny"),
    ("extend", "ny"),
    ("aligned", "ny"),
    ("aligned_more", "ny"),
    ("original", "fresh"),
    ("original", "extra"),
    ("original", "shared"),
)
ARMS = ("prior", "bounded", *FACTOR, "veto")


def select(flags, db, group, panel, pool):
    if (group, panel) not in JOBS or pool not in ("primary", "reserve", "recent"):
        raise ValueError("unknown universe")
    groups = ("ny", "extra") if panel == "shared" else (panel,)
    subset = {
        r["key"]: r
        for r in flags
        if r["group"] == group
        and r["panel"] in groups
        and int(r["pattern"])
        and (int(r["rank"]) > 12) == (pool == "reserve")
    }
    require(subset.keys() <= db.plans.keys())
    ordered = [p for p in db.plans.values() if p.key in subset]
    require([p.end for p in ordered] == sorted(p.end for p in ordered))
    return ordered, subset


def replay(db, book, ordered, flags, t):
    keys = {}
    for a in ("legacy", "prior", *FACTOR, "veto"):
        keys[a] = {p.key for p in ordered if p.end >= t and int(flags[p.key][a])}
    require(
        keys["veto"] == keys["prior"] & keys["both"] and keys["prior"] <= keys["legacy"]
    )

    def seq(a):
        return [p for p in ordered if p.key in keys[a]]

    for arm, acc, state in trial(
        db, book, seq("legacy"), keys["prior"], t, arms=("bounded",)
    ):
        if arm == "legacy":
            continue
        if arm == "prior":
            ref = acc
        if state is not None:
            check_state(db, book, state)
        yield arm, keys["prior"], acc
    cache = {}
    for a in FACTOR:
        signature = frozenset(keys[a])
        if signature not in cache:
            cache[signature] = accounts(db, book, seq(a), t)[1]
        yield a, keys[a], cache[signature]
    yield "veto", keys["veto"], bound(db, book, seq("veto"), t, ref)[1]


def details(tag, db, book, r):
    for k, x in sorted(r.tx.items()):
        p = db.plans[k]
        e = book.bank["halves"][k]
        spec = book.tape.meta[p.symbol]
        qty = x["qty"]
        risk = stress(p, spec, qty)
        next_qty, next_stress = next_pair(qty, spec["lotSz"], risk)
        require(p.side * (x["stop"] - p.stop) >= 0 and x["entry_time"] >= p.end)
        yield dict(
            **tag,
            key=k,
            symbol=p.symbol,
            market=p.market,
            side=p.side,
            entry_time=x["entry_time"],
            exit_end=x["exit_end"],
            entry=x["entry"],
            original=p.stop,
            stop=x["stop"],
            qty=qty,
            stress=risk,
            next_qty=next_qty,
            next_stress=next_stress,
            net=x["net"],
            peak=x["peak"],
            back=x["giveback"],
            trim=x["trim"],
            trim_px=e["trim_px"] if x["trim"] else 0,
            first=x["first"],
            first_px=e["half"] if x["first"] else 0,
            second=x["second"],
            final=x["final_px"],
            reason=x["reason"],
        )


def work(root, fit, group, panel):
    if group == "history":
        db, src = read(root / "earlypath"), root / "early"
    else:
        db, src = source(root / "later", panel)
    data = loadcsv(fit / "calls.csv")
    out = defaultdict(list)
    with StudyTape(src) as tape:
        book = Valuation(
            tape,
            {"halves": halves(db, tape)} if group == "history" else load(root / "bank"),
        )
        for pool in (
            ("primary", "reserve")
            if group == "history"
            else ("primary", "reserve", "recent")
        ):
            seq, flags = select(data, db, group, panel, pool)
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                for a, keys, runs in replay(db, book, seq, flags, t):
                    if a == "prior":
                        ref = runs
                    tag = {"group": group, "panel": panel, "pool": pool, "arm": a}
                    for c, r in runs.items():
                        fields = dict(**tag, fee=c[0], extra=c[1])
                        base = ref[c]
                        delta = compare(base, r, fields, None if i else out["delta"])
                        back = fsum(
                            max(
                                0.0,
                                x["giveback"] - base.tx.get(k, {}).get("giveback", 0.0),
                            )
                            for k, x in r.tx.items()
                        )
                        if a in ("bounded", "veto"):
                            require(not delta["larger"] and back < 1e-8)
                        out["accounts"].append(
                            dict(
                                **fields,
                                start=iso(t),
                                end=iso(bounds[-1]),
                                plans=len(keys),
                                stock_plans=sum(
                                    db.plans[k].market == "stock" for k in keys
                                ),
                                **r.v,
                                **delta,
                                more_back=back,
                            )
                        )
                        if pool != "recent" and len(starts) > 1:
                            out["restart"].extend(
                                windows(
                                    r.t, r.nav, list(r.tx.values()), fields, starts, i
                                )
                            )
                        if i:
                            continue
                        if c == (14, 0):
                            for k in sorted(set(keys) | base.tx.keys()):
                                bid = r.bids.get(k)
                                plan = db.plans[k]
                                out["trace"].append(
                                    dict(
                                        **tag,
                                        key=k,
                                        symbol=plan.symbol,
                                        stamp=plan.end,
                                        market=plan.market,
                                        pass_plan=int(k in keys),
                                        ordered=int(k in r.bids),
                                        quantity=0 if not bid else bid[2],
                                        touched=int(k in db.events["runner"]),
                                        entered=int(k in r.tx),
                                        net=r.tx.get(k, {}).get("net", 0.0),
                                        prior=base.tx.get(k, {}).get("net", 0.0),
                                    )
                                )
                        out["trades"].extend(details(fields, db, book, r))
                        periods = list(segments(r, fields, bounds))
                        same(fsum(x["net"] for x in periods), r.v["net"])
                        out["monthly"].extend(periods)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, fit, dest, expected=None):
    manifest()
    out = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        pending = [pool.submit(work, root, fit, *job) for job in JOBS]
        for task in pending:
            for name, z in task.result().items():
                out[name].extend(z)
    dest.mkdir()
    for name, z in sorted(out.items()):
        export(dest / (name + ".csv"), z)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
