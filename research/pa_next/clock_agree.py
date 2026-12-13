"""Post hoc six-scenario cap. Every restriction is on contemporaneous orders."""

import json
import sys
from collections import defaultdict
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from clock_profit import POLICIES, account, verify_plan
from clock_stress import replay
from clock_study import POOLS, choose, features, joint
from compare import export, loadcsv
from context_checks import realized
from probe_study import COSTS
from room_transfer import ORIGINS
from step_study import origin
from verify_minute import require, same

CASES = tuple((fee, stop) for fee in COSTS for stop in (0, 5))


def minimum(requests):
    if not requests:
        raise ValueError("no reference schedules")
    result = {}
    for k in sorted(set.intersection(*(set(b) for b in requests))):
        values = [b[k] for b in requests]
        t, v, q = min(values, key=lambda x: x[2])
        require(
            type(t) is int
            and t > 0
            and all(
                x == t and isfinite(y) and isfinite(z) and 0 < v <= y and 0 < q <= z
                for x, y, z in values
            )
        )
        for _, value, qty in values:
            same(v / q, value / qty)
        result[k] = (t, v, q)
    return result


def cycle(db, tape, bank, ledgers, seq, start, mode, initial):
    result = {}
    for fee, stop in CASES:
        ref = initial[fee, stop] if initial is not None else None
        if stop:
            bids, tx, v = replay(
                db, tape, bank, ledgers[fee], fee, start, mode, seq, ref
            )
            time = nav = None
        else:
            v, tx, bids, time, nav = account(db, tape, seq, bank, fee, start, mode, ref)
        result[fee, stop] = (bids, tx, v, time, nav)
    return result


def align(db, tape, bank, ledgers, seq, start, mode, source):
    runs = source
    for step in range(len(seq) + 2):
        bounds = minimum([x[0] for x in runs.values()])
        if all(x[0] == bounds for x in runs.values()):
            return runs, step
        runs = cycle(
            db, tape, bank, ledgers, seq, start, mode, dict.fromkeys(CASES, bounds)
        )
    raise ValueError("nonconverging request caps")


def run(root, folder, trial, budget, paid, dest, expected=None):
    verify_plan()
    require(
        sha256(
            Path(__file__)
            .with_name("clock57_consensus.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "835c6048db5f71926b4eea2be7e45bb6c654307555cfd20cb74cb1131b58180a"
    )
    dest.mkdir()
    db = joint(root, folder)
    flags = features(root, folder)
    bank = json.loads((trial / "exits.json").read_text())
    ledgers = {
        fee: {k: dict(e, net_r=realized(e, fee, True)) for k, e in bank.items()}
        for fee in COSTS
    }
    prior = {}
    for src, name, extra in ((budget, "restarts", 0), (paid, "paid", 5)):
        for x in loadcsv(src / (name + ".csv")):
            key = (
                x["sample"],
                x["variant"],
                x["policy"],
                x["start"],
                int(x["fee"]),
                extra,
            )
            require(key not in prior)
            prior[key] = x
    tables = defaultdict(list)
    with StudyTape(root) as tape:
        for pool in POOLS:
            starts, _ = origin("both", pool, ORIGINS)
            chosen = choose(flags, pool)
            for arm in ("ny", "shared", "adapted"):
                for i, start in enumerate(starts):
                    seq = [
                        p
                        for k, p in db.plans.items()
                        if k in chosen[arm] and p.end >= start
                    ]
                    ref = prefix = None
                    for mode in POLICIES:
                        original = cycle(db, tape, bank, ledgers, seq, start, mode, ref)
                        if mode == "original":
                            ref = {a: z[0] for a, z in original.items()}
                        results, passes = align(
                            db, tape, bank, ledgers, seq, start, mode, original
                        )
                        keyset = results[14, 0][1]
                        tag = {"sample": pool, "variant": arm, "policy": mode}
                        for (fee, stop), (bids, tx, v, t, nav) in results.items():
                            stored = prior.pop((pool, arm, mode, iso(start), fee, stop))
                            old, baseline, check, _, _ = original[fee, stop]
                            for field in (
                                "n",
                                "orders",
                                "net",
                                "dd_cash",
                                "cash_high",
                                "worst",
                            ):
                                same(stored[field], check[field])
                            require(
                                tx.keys() == keyset.keys()
                                and tx.keys() <= baseline.keys()
                            )
                            for k, x in tx.items():
                                require(
                                    x["qty"] == keyset[k]["qty"]
                                    and x["qty"] <= baseline[k]["qty"]
                                    and x["net"] >= min(0.0, baseline[k]["net"]) - 1e-8
                                )
                                same(
                                    x["net"],
                                    realized(bank[k], fee, bool(stop)) * x["risk"],
                                )
                            if stop:
                                basic = results[fee, 0][2]
                                same(v["net"], basic["stress"])
                                same(v["net"] + v["stop_fees"], basic["net"])
                            tables["agreed"].append(
                                dict(
                                    **tag,
                                    start=iso(start),
                                    fee=fee,
                                    extra=stop,
                                    passes=passes,
                                    raw=check["net"],
                                    raw_n=len(baseline),
                                    raw_orders=len(old),
                                    n=len(tx),
                                    orders=len(bids),
                                    net=v["net"],
                                    worst=v["worst"],
                                    dd=v["dd_cash"],
                                    first=sum(bool(x["first"]) for x in tx.values()),
                                    second=sum(
                                        x["reason"] in ("target", "gap_target")
                                        for x in tx.values()
                                    ),
                                    breaches=v["breaches"] if stop else v["crossings"],
                                    giveback="" if stop else v["giveback"],
                                    flips="" if stop else v["positive_to_loss"],
                                )
                            )
                            if fee == 14 and stop == 0 and i == 0:
                                for p in seq:
                                    k = p.key
                                    tables["orders"].append(
                                        dict(
                                            **tag,
                                            key=k,
                                            prior=old.get(k, [0, 0, 0])[2],
                                            qty=bids.get(k, [0, 0, 0])[2],
                                            net=tx.get(k, {}).get("net", ""),
                                            pre=baseline.get(k, {}).get("net", ""),
                                        )
                                    )
                                if pool != "recent":
                                    for a, b in pairwise(ORIGINS):
                                        tables["monthly"].append(
                                            dict(
                                                **tag,
                                                start=iso(a),
                                                n=sum(
                                                    a <= x["entry_time"] < b
                                                    for x in tx.values()
                                                ),
                                                net=float(
                                                    nav[t <= b][-1] - nav[t <= a][-1]
                                                ),
                                            )
                                        )
                        if not i and seq:
                            cutoff = seq[len(seq) // 2].end
                            short = [p for p in seq if p.end <= cutoff]
                            shortened = cycle(
                                db, tape, bank, ledgers, short, start, mode, prefix
                            )
                            if mode == "original":
                                prefix = {a: z[0] for a, z in shortened.items()}
                            partial, _ = align(
                                db, tape, bank, ledgers, short, start, mode, shortened
                            )
                            for case in CASES:
                                for part, full in [
                                    (partial, results),
                                    (shortened, original),
                                ]:
                                    require(
                                        part[case][0]
                                        == {
                                            k: v
                                            for k, v in full[case][0].items()
                                            if v[0] <= cutoff
                                        }
                                    )
                print(pool, arm, flush=True)
    require(not prior)
    for name, rows in sorted(tables.items()):
        export(dest / (name + ".csv"), rows)
        print(name, len(rows), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
