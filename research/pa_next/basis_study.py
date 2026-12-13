"""Evaluate each gate as a new causal order stream under unchanged PA58 caps."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import pairwise
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_fit import ARMS, manifest
from chain_study import iso
from clock_study import POOLS, joint
from compare import export, loadcsv
from opening_paths import read
from probe_study import windows
from recent_inputs import SHIFT
from room_transfer import ORIGINS
from runner_ledger import Valuation, agree, cycle
from runner_paths import load
from step_study import origin
from verify_minute import require, same

PANELS = ("ny", "extra", "shared", "fresh")


VETO = ("closed_veto", "equation_veto")
ALL = ARMS + VETO


def extension():
    manifest()
    require(
        sha256(
            Path(__file__)
            .with_name("payoff59_extension.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "0983767b7ed781a6a597b9d5ae385899db8967341842d33a7b735d6f3f2b1089"
    )


def bound(db, book, seq, start, ref):
    raw = cycle(
        db,
        book,
        seq,
        "halves",
        start,
        "first_gain",
        {case: x.bids for case, x in ref.items()},
    )
    current = agree(db, book, seq, "halves", start, "first_gain", raw)
    for case, r in current.items():
        old = ref[case]
        require(r.bids.keys() <= old.bids.keys() and r.tx.keys() <= old.tx.keys())
        for k, (t, amount, q) in r.bids.items():
            stamp, cap, qty = old.bids[k]
            require(stamp == t and amount <= cap and q <= qty)
        for k, x in r.tx.items():
            base = old.tx[k]
            require(
                x["qty"] <= base["qty"]
                and x["net"] >= min(0.0, base["net"]) - 1e-8
                and x["giveback"] <= base["giveback"] + 1e-8
            )
        require(
            r.v["debit"] >= old.v["debit"] - 1e-8
            and r.v["giveback"] <= old.v["giveback"] + 1e-8
        )
    return raw, current


def source(root, panel):
    return (
        (read(root / "fresh"), root / "fresh")
        if panel == "fresh"
        else (joint(root, root / "extra"), root)
    )


def select(rows, panel, pool, arm, start):
    if panel not in PANELS or pool not in POOLS or arm not in ALL:
        raise ValueError("unknown configuration")
    if pool == "recent" and start < SHIFT:
        raise ValueError("recent clock")
    groups = ("ny", "extra") if panel == "shared" else (panel,)
    return {
        r["key"]
        for r in rows
        if r["panel"] in groups
        and int(r["stamp"]) >= start
        and (int(r["rank"]) > 12) == (pool == "reserve")
        and int(r["pattern"])
        and int(r[arm.removesuffix("_veto")])
        and (arm not in VETO or int(r["legacy"]))
    }


def accounts(db, book, seq, start):
    plain = cycle(db, book, seq, "halves", start, "original")
    raw = cycle(
        db,
        book,
        seq,
        "halves",
        start,
        "first_gain",
        {k: v.bids for k, v in plain.items()},
    )
    return raw, agree(db, book, seq, "halves", start, "first_gain", raw)


def compare(old, new, tag, detail):
    rows = []
    for k in sorted(old.tx.keys() | new.tx.keys()):
        before, after = old.tx.get(k, {}), new.tx.get(k, {})
        v = before or after
        a, b = before.get("net", 0.0), after.get("net", 0.0)
        q, r = before.get("qty", 0.0), after.get("qty", 0.0)
        reason = (
            "added" if not q else "removed" if not r else "scaled" if q != r else "same"
        )
        if q and r:
            for f in (
                "entry_time",
                "exit_end",
                "entry",
                "final_px",
                "first",
                "trim",
                "reason",
            ):
                require(before[f] == after[f])
            same(a * r, b * q)
        if reason == "same":
            same(a, b)
        rows.append(
            dict(
                **tag,
                key=k,
                symbol=v["symbol"],
                market=v["market"],
                side=v["side"],
                time=v["entry_time"],
                end=v["exit_end"],
                kind=reason,
                qty_old=q,
                qty=r,
                old=a,
                net=b,
                change=b - a,
                larger=int(b < min(0.0, a) - 1e-8),
                back_old=before.get("giveback", 0.0),
                back=after.get("giveback", 0.0),
                peak=after.get("peak", 0.0),
                first=v["first"],
                trim=v["trim"],
                second=v["second"],
                why=v["reason"],
            )
        )
    if detail is not None:
        detail.extend(rows)
    total = {}
    for name in ("added", "removed", "scaled", "same"):
        parts = [r for r in rows if r["kind"] == name]
        total[name] = len(parts)
        total[name + "_net"] = fsum(r["change"] for r in parts)
    same(new.v["net"] - old.v["net"], fsum(x["change"] for x in rows))
    return dict(
        **total,
        larger=sum(x["larger"] for x in rows),
        lost=fsum(max(0.0, min(x["old"], 0.0) - x["net"]) for x in rows),
    )


def run_panel(root, paths, fit, panel):
    db, folder = source(root, panel)
    flags = loadcsv(fit / "calls.csv")
    tables = defaultdict(list)
    with StudyTape(folder) as tape:
        book = Valuation(tape, load(paths))
        for pool in POOLS:
            starts, _ = origin("both", pool, ORIGINS)
            for i, start in enumerate(starts):
                ref = None
                cache = {}
                for arm in ALL:
                    keys = frozenset(select(flags, panel, pool, arm, start))
                    seq = [p for k, p in db.plans.items() if k in keys]
                    require(len(seq) == len(keys))
                    key = arm in VETO, keys
                    if key not in cache:
                        cache[key] = (
                            bound(db, book, seq, start, ref)
                            if arm in VETO
                            else accounts(db, book, seq, start)
                        )
                    raw, result = cache[key]
                    if arm == "legacy":
                        ref = result
                    require(ref is not None)
                    tag = {"panel": panel, "pool": pool, "arm": arm}
                    for case, x in result.items():
                        fee, extra = case
                        fields = dict(**tag, fee=fee, extra=extra)
                        delta = compare(
                            ref[case], x, fields, None if i else tables["trades"]
                        )
                        baseline = raw[case]
                        tables["accounts"].append(
                            dict(
                                **fields,
                                start=iso(start),
                                plans=len(seq),
                                raw=baseline.v["net"],
                                raw_n=baseline.v["n"],
                                **x.v,
                                **delta,
                            )
                        )
                        if pool != "recent":
                            tables["windows"].extend(
                                windows(
                                    x.t, x.nav, list(x.tx.values()), fields, ORIGINS, i
                                )
                            )
                        if i or case != (14, 0):
                            continue
                        for p in seq:
                            k = p.key
                            tables["orders"].append(
                                dict(
                                    **tag,
                                    key=k,
                                    signal=p.end,
                                    reserved=baseline.bids.get(k, (0, 0, 0))[2],
                                    qty=x.bids.get(k, (0, 0, 0))[2],
                                    triggered=int(k in book.bank["halves"]),
                                    filled=int(k in x.tx),
                                )
                            )
                        if pool == "recent":
                            continue
                        for a, b in pairwise(ORIGINS):
                            month = iso(a)
                            tables["monthly"].append(
                                dict(
                                    **tag,
                                    start=month,
                                    n=sum(
                                        a <= v["entry_time"] < b for v in x.tx.values()
                                    ),
                                    plans=sum(a <= p.end < b for p in seq),
                                    net=float(
                                        x.nav[x.t <= b][-1] - x.nav[x.t <= a][-1]
                                    ),
                                )
                            )
    print(panel, len(tables["accounts"]), flush=True)
    return dict(tables)


def run(root, paths, fit, dest, expected=None):
    extension()
    dest.mkdir()
    tables = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(run_panel, root, paths, fit, panel) for panel in PANELS]
        for job in jobs:
            for name, z in job.result().items():
                tables[name].extend(z)
    for name, z in sorted(tables.items()):
        export(dest / (name + ".csv"), z)
        print(name, len(z))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
