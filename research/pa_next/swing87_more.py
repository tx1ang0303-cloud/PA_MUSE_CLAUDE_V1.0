"""Additional wick-stage tests and matched earlier joint crypto panels."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from channel82_run import record
from compare import export
from early83_run import archives_for, compare
from failure85_verify import verify_account
from floor72_run import STANDARD
from peers86_run import panels
from peers86_signal import concentration, generate
from peers86_verify import cash
from swing87_earlier import booked as extra
from swing87_earlier import check
from swing87_earlier import split as additional
from swing87_engine import booked, split
from swing87_verify import audit_stops, checked_decisions, eligibility
from trend70_data import date
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_rank import DAY


def strings(r):
    return {k: str(v) for k, v in r.items()}


def paired(parent):
    _, x, _ = panel(parent / "raw/baseline", parent / "raw/outside", "original")
    _, y, _ = panel(parent / "raw/baseline", parent / "raw/outside", "outside")
    specs = x | y
    archive = {
        w: (z, lo, hi) for w, z, _, lo, hi in archives_for(parent, x, "original")
    }
    periods = set()
    for w, z, _, lo, hi in archives_for(parent, y, "outside"):
        a, start, stop = archive[w]
        require(start == lo and stop == hi and set(a).isdisjoint(z))
        require(periods.isdisjoint(range(lo, hi, DAY)))
        periods.update(range(lo, hi, DAY))
        d = a | z
        u = generate(d, specs, rank(d, specs), lo, hi)
        yield w, d, d, specs, u, lo, hi, STANDARD
    require(len(periods) == 486)


def cases(u, data, specs, rates, lo, hi, kw, older):
    if older:
        yield from booked(split(u), data, specs, rates, lo, hi, kw)
    for arm, b in extra(additional(u), data, specs, rates, lo, hi, kw):
        if arm != "clock" or not older:
            yield arm, b


def worker(task):
    parent, minutes, pool = task
    check()
    old = pool == "paired"
    iterator = paired(parent) if old else panels(parent, minutes, pool)
    tabs = defaultdict(list)
    for w, raw, data, specs, u, lo, hi, modes in iterator:
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for mode, kw in modes.items():
            clock = []
            shadow = {}
            for arm, b in cases(u, data, specs, rates, lo, hi, kw, old):
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                record(tabs, k, b, data, lo, hi)
                h = tabs["accounts"][-1]
                h.update(
                    startdate=date(lo),
                    lastdate=date(hi - 1),
                    **concentration(b.trades),
                    shifted=sum(r["moves"] != "[]" for r in b.trades),
                    raises=sum(len(json.loads(r["moves"])) for r in b.trades),
                )
                target = {"strict": "gated", "mid": "wick"}.get(arm, arm)
                plans = {(p.s, p.t): p for p in eligibility(u, target, shadow)}
                log = [strings(r) for r in b.log]
                decisions = [strings(r) for r in b.decisions.values()]
                checked = checked_decisions(decisions, log, plans, kw, data, hi)
                trades = [strings(dict(r, arm=arm)) for r in b.trades]
                if "minute" in mode:
                    require(not b.reasons["gap"] and not h["gaps"])
                verify_account(
                    strings(h), trades, log, plans, specs, data, mode, kw, hi, {}
                )
                cash(strings(h), trades)
                for z in trades:
                    if arm in ("mid", "strict"):
                        require(all(not move[-1] for move in json.loads(z["moves"])))
                        z["arm"] = "wick"
                    audit_stops(z, data[z["s"]], float(specs[z["s"]]["tickSz"]), kw)
                if arm == "clock":
                    clock = b.trades
                    shadow = checked
                elif arm != "guard":
                    tabs["changes"].extend(
                        dict(**k, against="clock", **r)
                        for r in compare(clock, b.trades)
                    )
        print(pool, w, flush=True)
    return tabs


def main(parent, minutes, dest):
    dest.mkdir()
    tabs = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        for sample in pool.map(
            worker, [(parent, minutes, k) for k in (*POOLS, "paired")]
        ):
            for k, rows in sample.items():
                tabs[k].extend(rows)
    require(len(tabs["accounts"]) == 104 * 3 + 20 * 14)
    for k, rows in tabs.items():
        export(dest / (k + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
