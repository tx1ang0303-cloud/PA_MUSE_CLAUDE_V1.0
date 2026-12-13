"""Test dependence on individual plans before both allocation and cost agreement."""

import json
import sys
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from clock_agree import CASES, align, cycle
from clock_profit import verify_plan
from clock_study import choose, features, joint
from compare import export, loadcsv
from context_checks import realized
from pair_review import pick
from probe_study import COSTS
from room_transfer import ORIGINS
from verify_minute import require, same


def run(root, folder, trial, aligned, dest, expected=None):
    verify_plan()
    dest.mkdir()
    db = joint(root, folder)
    flags = features(root, folder)
    bank = json.loads((trial / "exits.json").read_text())
    ledgers = {
        fee: {k: dict(e, net_r=realized(e, fee, True)) for k, e in bank.items()}
        for fee in COSTS
    }
    saved = loadcsv(aligned / "agreed.csv")
    rows = []
    with StudyTape(root) as tape:
        for pool in ("primary", "reserve"):
            chosen = choose(flags, pool)
            for arm in ("ny", "shared", "adapted"):
                keys = chosen[arm]
                for omit in ["", *sorted(keys)]:
                    seq = [p for k, p in db.plans.items() if k in keys and k != omit]
                    start = ORIGINS[0]
                    regular = cycle(
                        db, tape, bank, ledgers, seq, start, "original", None
                    )
                    conservative = cycle(
                        db,
                        tape,
                        bank,
                        ledgers,
                        seq,
                        start,
                        "first_gain",
                        {case: x[0] for case, x in regular.items()},
                    )
                    result, _ = align(
                        db, tape, bank, ledgers, seq, start, "first_gain", conservative
                    )
                    for fee, stop in CASES:
                        bids, tx, v, _, _ = result[fee, stop]
                        require(
                            omit not in bids and tx.keys() == result[14, 0][1].keys()
                        )
                        old = regular[fee, stop][1]
                        for k, x in tx.items():
                            require(
                                x["qty"] == result[14, 0][1][k]["qty"]
                                and x["qty"] <= old[k]["qty"]
                                and x["net"] >= min(0.0, old[k]["net"]) - 1e-8
                            )
                        if stop:
                            same(v["net"], result[fee, 0][2]["stress"])
                        tag = {
                            "sample": pool,
                            "variant": arm,
                            "fee": fee,
                            "extra": stop,
                        }
                        if not omit:
                            (match,) = pick(
                                saved, **tag, start="2025-02-01", policy="first_gain"
                            )
                            same(match["net"], v["net"])
                            same(match["dd"], v["dd_cash"])
                        rows.append(
                            dict(
                                **tag,
                                removed=omit,
                                net=v["net"],
                                n=v["n"],
                                dd=v["dd_cash"],
                                fees=fsum(
                                    realized(bank[k], fee, False) * x["risk"] - x["net"]
                                    for k, x in tx.items()
                                ),
                            )
                        )
    export(dest / "removed.csv", rows)
    print(len(rows))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
