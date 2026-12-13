"""Fresh-start monthly NAV vs realized-ledger account, plus an optimistic target-distance diagnostic."""

import sys
from contextlib import ExitStack
from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np

from analog_study import account, verify_positions
from attempt_pool import SPAN, Union, join
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from level_study import RULES, create, select
from minute import unit
from verify_minute import require, same
from wave_pool import calendar


def run(data, pin, out):
    out.mkdir()
    starts = calendar("all")
    previous = {(r["rule"], r["start"]): r for r in loadcsv(pin) if int(r["fee"]) == 14}
    require(len(previous) == len(starts) * len(RULES))
    rows = []
    with ExitStack() as stack:

        def get(name):
            tape = stack.enter_context(StudyTape(data / name))
            tape.prices = lru_cache(None)(tape._fetch)
            return tape, create(tape, data / name)

        a, x = get("inputs")
        b, y = get("extra")
        c, z = get("broad")
        db = join(join(x, y), z)
        tape = Union(Union(a, b), c)
        for m in RULES:
            v = select(db, "all", m)
            for start, finish in zip(starts, starts[1:] + [SPAN[1]], strict=True):
                trades, _orders, _slots, _counts, _money, cash = account(
                    db, tape, v, 14, start
                )
                t, nav, _, _ = verify_positions(
                    trades,
                    v.entries,
                    tape,
                    db.series,
                    14,
                    cash,
                    bounds=(start, SPAN[1]),
                )
                base = previous[m, iso(start)]
                same(nav[-1] - 500, base["net"])
                require(len(trades) == int(base["n"]))
                if start == SPAN[0]:
                    clock, full = t, nav

                def mark(u, v, t0):
                    return float(v[np.searchsorted(u, t0, side="right") - 1])

                pnl = mark(t, nav, finish) - 500
                held = [x for x in trades if x["entry_time"] < finish]
                live = sum(x["exit_end"] > finish for x in held)
                if not live:
                    same(pnl, fsum(x["net"] for x in held))
                start_cash = mark(clock, full, start)
                change = mark(clock, full, finish) - start_cash
                candidates = [p for p in v.seq if start <= p.end < finish]
                # Hypothetical scenario only. Full fixed risk at each signal, both targets, no fees, no lot or participation cap.
                optimistic = fsum(
                    1.25 * p.side * ((p.partial + p.target) / 2 - p.entry) / unit(p)
                    for p in candidates
                )
                rows.append(
                    {
                        "rule": m,
                        "start": iso(start),
                        "end": iso(finish),
                        "full_month": int(start != SPAN[0]),
                        "signals": len(candidates),
                        "fills": len(held),
                        "equity": sum(x["market"] == "stock" for x in held),
                        "open_count": live,
                        "fresh": pnl,
                        "fresh_pct": pnl / 5,
                        "continuous": change,
                        "continuous_pct": change * 100 / start_cash,
                        "optimistic": optimistic,
                    }
                )
            same(
                fsum(r["continuous"] for r in rows if r["rule"] == m),
                previous[m, iso(SPAN[0])]["net"],
            )
            print(m, len(rows), flush=True)
    export(out / "monthly.csv", rows)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
