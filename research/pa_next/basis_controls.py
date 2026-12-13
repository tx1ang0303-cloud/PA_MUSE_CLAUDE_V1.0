"""Ex-post robustness diagnostics, never used to admit a plan."""

import sys
from decimal import ROUND_CEILING
from decimal import Decimal as D
from itertools import combinations
from math import comb
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import accounts, bound, extension, select, source
from compare import export, loadcsv
from edge_budget import shock_rate
from room_transfer import ORIGINS
from runner_ledger import Valuation, cycle
from runner_paths import load
from verify_minute import require, same


def opportunity(db, book, rows):
    t = ORIGINS[6]
    keys = {
        x["key"]
        for x in rows
        if x["panel"] == "ny"
        and int(x["rank"]) <= 12
        and int(x["pattern"])
        and t <= int(x["stamp"]) < ORIGINS[14]
    }
    seq = [p for k, p in db.plans.items() if k in keys]
    plain = cycle(db, book, seq, "halves", t, "original")
    raw, agreed = accounts(db, book, seq, t)
    for case, x in agreed.items():
        (first,) = x.tx.values()
        require(
            not first["first"]
            and not first["trim"]
            and first["reason"] == "stop"
            and first["symbol"] == "PEPE"
        )
        same(plain[case].tx[first["key"]]["net"], first["net"])
        headroom = first["net"] / 2 if first["net"] > 0 else 6.25 + first["net"]
        later = [p for p in seq if p.end >= first["exit_end"]]
        need = []
        for p in later:
            spec = book.tape.meta[p.symbol]
            tick = D(spec["lotSz"])
            lots = (D(spec["minSz"]) / tick).to_integral_value(rounding=ROUND_CEILING)
            qty = float(lots * tick * 2)
            amount = shock_rate(p, 0.02) * qty * p.entry * float(spec["ctVal"]) * 1.001
            need.append(amount)
        yield {
            "fee": case[0],
            "extra": case[1],
            "plans": len(seq),
            "plain": plain[case].v["net"],
            "plain_n": len(plain[case].tx),
            "raw": raw[case].v["net"],
            "raw_n": len(raw[case].tx),
            "agreed": x.v["net"],
            "n": len(x.tx),
            "key": first["key"],
            "first_exit": first["exit_end"],
            "headroom": headroom,
            "later": len(later),
            "would_exceed": sum(u > headroom + 1e-8 for u in need),
            "min_risk": min(need),
        }


def controls(db, book, rows):
    t = ORIGINS[0]
    keys = select(rows, "ny", "primary", "legacy", t)
    kept = select(rows, "ny", "primary", "closed_veto", t)
    seq = [p for k, p in db.plans.items() if k in keys]
    _, old = accounts(db, book, seq, t)
    _, target = bound(db, book, [p for p in seq if p.key in kept], t, old)
    tx = old[14, 0].tx
    denied = set(tx) - kept
    coins = sorted(k for k in tx if tx[k]["market"] == "crypto")
    require(denied <= set(coins) and len(coins) == 9 and len(denied) == 4)
    chosen = 0
    for combo in combinations(coins, len(denied)):
        omit = set(combo)
        _, r = bound(db, book, [p for p in seq if p.key not in omit], t, old)
        is_selected = omit == denied
        chosen += int(is_selected)
        directional = sorted(tx[k]["side"] for k in combo) == sorted(
            tx[k]["side"] for k in denied
        )
        for case, x in r.items():
            ref = target[case].v
            if is_selected:
                for f in ("net", "n", "dd", "giveback", "debit"):
                    same(x.v[f], ref[f])
            yield dict(
                fee=case[0],
                extra=case[1],
                skip="|".join(combo),
                selected=int(is_selected),
                direction=int(directional),
                **x.v,
                at_least=int(x.v["net"] >= ref["net"] - 1e-8),
                no_more=int(x.v["giveback"] <= ref["giveback"] + 1e-8),
                no_worse=int(x.v["debit"] >= ref["debit"] - 1e-8),
            )
    require(chosen == 1)


def run(root, paths, fit, dest, expected=None):
    extension()
    dest.mkdir()
    db, folder = source(root, "ny")
    rows = loadcsv(fit / "calls.csv")
    with StudyTape(folder) as tape:
        book = Valuation(tape, load(paths))
        window = list(opportunity(db, book, rows))
        placebo = list(controls(db, book, rows))
        require(len(placebo) == 6 * comb(9, 4))
        export(dest / "choices.csv", placebo)
        export(dest / "friction.csv", window)
        print(len(window), len(placebo))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
