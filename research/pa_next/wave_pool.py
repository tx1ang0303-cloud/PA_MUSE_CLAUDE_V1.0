"""One account across calendars. No reset when a new cohort comes online."""

import json
import sys
from contextlib import ExitStack
from decimal import ROUND_CEILING
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path

from account import amounts, choose
from analog_queue import compare
from analog_study import account, run_one, stock
from archive import utc
from attempt_matched import match
from attempt_pool import SPAN, Union, join
from balance_study import StudyTape
from compare import export, loadcsv
from verify_minute import require, same
from wave_study import MODES, QUEUE, RULES, control, create, select
from wave_verify import wallets


def calendar(n):
    require(n == "all")
    return [SPAN[0]] + [
        t
        for y in range(2022, 2027)
        for m in range(1, 13)
        if SPAN[0] < (t := utc(f"{y}-{m:02d}-01") // 1000) < SPAN[1]
    ]


def matched(tape, db, groups, dest):
    match(tape, groups, dest, modes=MODES, wave=True)
    rows = []
    for v in loadcsv(dest / "matched.csv"):
        e = db.events[v["mode"]][v["key"]]
        r = e["unit"] * float(v["qty"]) * float(tape.meta[e["symbol"]]["ctVal"])
        gross = r * e["gross_r"]
        fees = r * 2 * e["cost_r"]
        funding = r * e["carry_r"]
        same(gross - fees - funding, v["net"])
        rows.append(
            dict(
                **v,
                symbol=e["symbol"],
                side=e["side"],
                gross=gross,
                fees=fees,
                funding=funding,
                raised=e.get("wave_raised", 0),
                skipped=e.get("wave_strong", 0),
                armed=e.get("net_armed", 0),
            )
        )
    export(dest / "effects.csv", rows)


def explain_stock(tape, db, root):
    rows = []

    def trace(now, block, held, capital, limits):
        for p in block:
            if p.market != "stock":
                continue
            s = tape.meta[p.symbol]
            limit = limits[p.key]
            lot = D(s["lotSz"])
            qty = (
                2
                * lot
                * (D(s["minSz"]) / lot).to_integral_value(rounding=ROUND_CEILING)
            )
            least = qty * D(s["ctVal"]) * D(str(p.entry)) * D("1.001")
            reject = choose(
                now,
                block,
                held,
                capital,
                tape.meta,
                "batch",
                limits,
                side_limits=db.guards,
            )[-1]
            size = amounts(p, s, capital, notional=limit) if limit else None
            require(
                len(block) == 1
                and not size
                and reject["below_minimum"] == 1
                and limit < float(least)
            )
            rows.append(
                {
                    "symbol": p.symbol,
                    "key": p.key,
                    "entry": p.entry,
                    "capital": capital,
                    "raw": db.caps[p.key],
                    "limit": limit,
                    "minimum": least,
                    "qty": qty,
                    "trigger": int(p.key in db.events["adaptive"]),
                }
            )

    t, d, *_ = account(
        db, tape, select(db, "late", "single"), 14, db.bounds["late"][0], observe=trace
    )
    require(
        not any(r["market"] == "stock" for r in t)
        and not any("/stock/" in r["key"] for r in d)
    )
    export(root / "stock_limits.csv", rows)


def pooled(tape, db, groups, dest):
    db.starts = calendar
    db.rollover = True
    d = dest / "evidence"
    d.mkdir(parents=True)
    depth = []
    for root in groups:
        depth.extend(json.loads((root / "evidence/depth.json").read_text()))
    (d / "depth.json").write_text(json.dumps(depth, allow_nan=False))
    run_one("all", tape, db, dest, rules=RULES, selector=select, reference=control)
    print("ledger", dest, flush=True)
    matched(tape, db, groups, dest / "all")
    compare("all", tape, db, dest / "all_queue", rules=QUEUE, selector=select)
    stock(tape, db, d, dest, rules=RULES, selector=select, modes=MODES, sample="all")
    audit = dest / "audit"
    audit.mkdir()
    wallets(dest, tape, db, audit, ("all",), {"all": "stock_all"})


def run(data, root, dest):
    dest.mkdir(exist_ok=True)
    with ExitStack() as stack:

        def source(name):
            src = data / name
            tape = stack.enter_context(StudyTape(src))
            tape.prices = lru_cache(None)(tape._fetch)
            return tape, create(tape, src)

        a, x = source("inputs")
        b, y = source("extra")
        groups = [root / "original", root / "additional"]
        u = Union(a, b)
        core = join(x, y)
        pooled(u, core, groups, dest / "core")
        c, z = source("rolling")
        outside = root / "outside"
        matched(c, z, [outside], outside / "late")
        explain_stock(c, z, outside)
        pooled(Union(u, c), join(core, z), groups + [outside], dest / "expanded")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
