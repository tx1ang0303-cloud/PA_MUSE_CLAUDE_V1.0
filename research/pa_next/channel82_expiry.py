"""Compare anchor and fill clocks on the same original ideas and fresh accounts."""

import sys
from collections import defaultdict
from pathlib import Path

from channel82_audit import bootstrap
from channel82_clock import Anchored, check_expiry
from channel82_diff import explain
from channel82_reconcile import verify_fill
from channel82_run import record
from channel82_signal import tag
from channel82_wait import Waiting
from compare import export, loadcsv
from floor72_run import MAIN, MINUTE, STANDARD
from follow73_audit import test_phase
from retain76_audit import observe
from scale81_audit import group, key
from swing74_run import attribution, delta
from trend70_data import JOIN, LAST, RECENT, START
from value75_minute import minutes
from value75_more import keep
from value75_panel import POOLS, panel
from value75_signals import build
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_book import run
from wave71_rank import DAY


def verify_exit(r, p, bars, tick, flag, mode, kw, hi, spec):
    z = {k: str(v) for k, v in r.items()}
    z["arm"] = "either"
    a = bars[0]
    verify_fill(z, a, tick, p, flag, kw)
    ledger(z, spec, bars, mode)
    test_phase(dict(z, arm="extend"), bars, mode)
    observe(dict(z, arm="guard"), bars, mode)
    if not r["touch"]:
        return
    w = kw.get("bar", 900)
    deadline = r["touch"] + DAY
    if r["extended"]:
        require(r["extended"] < deadline)
        deadline += DAY * 2
    j = a[:, 0].searchsorted(deadline - w)
    while j < len(a) and a[j, 5] <= 0:
        j += 1
    if j == len(a) or a[j, 0] >= hi:
        return
    require(r["end"] <= a[j, 0] + w)
    if r["tag"] == "time":
        require(r["end"] == a[j, 0] + w)
        close(r["exit"], a[j, 4])


def typed(z):
    return [
        {
            k: (
                float(v)
                if k in ("net", "lots", "fill")
                else int(v)
                if k in ("side", "origin", "start", "t")
                else v
            )
            for k, v in r.items()
        }
        for r in z
    ]


def main(parent, rolling, waits, dest):
    check_expiry()
    tabs = defaultdict(list)
    refs = group(loadcsv(waits / "trades.csv"))
    accounts = {key(r): r for r in loadcsv(waits / "accounts.csv")}
    for pool in POOLS:
        print(pool, flush=True)
        data, specs, ranks = panel(
            parent / "raw/baseline", parent / "raw/outside", pool
        )
        ideas = build(data, specs, ranks)
        ps = [p for p in ideas if keep(p, "drive")]
        lookup = {(p.s, p.t): p for p in ps}
        flags = frozenset(i for i, c in tag(ps, data).items() if not c.admit("protect"))
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for window, lo, hi, modes in (
            ("full", START, LAST, MAIN),
            ("recent", RECENT, LAST, STANDARD),
            ("common", START, JOIN, STANDARD),
            ("common", START, JOIN, MINUTE),
        ):
            d = (
                minutes(parent / "raw/outside", data, ideas)
                if "minute" in modes
                else data
            )
            for mode, kw in modes.items():
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": window,
                    "mode": mode,
                    "arm": "clock",
                }
                rule = Waiting(route="either", flags=flags, **kw)
                b = run(ps, d, specs, rates, rule, lo, hi, trade_type=Anchored)
                record(tabs, k, b, d, lo, hi)
                x = tabs["accounts"][-1]
                orders(b.log, len(b.trades))
                for row in b.trades:
                    s = row["s"]
                    i = s, row["t"]
                    spec = specs[s]
                    verify_exit(
                        row,
                        lookup[i],
                        d[s],
                        float(spec["tickSz"]),
                        i in flags,
                        mode,
                        kw,
                        hi,
                        spec,
                    )
                for arm in ("guard", "either"):
                    ix = pool, "drive", window, mode, arm
                    ref = accounts[ix]
                    z = typed(refs[ix])
                    current = [{j: str(v) for j, v in r.items()} for r in b.trades]
                    details = list(explain(x, refs[ix], current))
                    for r in details:
                        r["against"] = arm
                    tabs["attribution"].extend(details)
                    pairs = list(delta(z, b.trades))
                    counts = attribution(pairs)
                    gain = counts["gain"]
                    close(gain, x["net"] - float(ref["net"]))
                    close(gain, details[0]["gain"])
                    if mode in ("base", "stress") and window in ("full", "recent"):
                        gates = {
                            "positive": x["net"] > 0,
                            "profit": gain >= -1e-8,
                            "dd": x["dd"] <= float(ref["dd"]) + 1e-8,
                            "back": x["back"] <= float(ref["back"]) + 1e-8,
                            "no_worse": not any(
                                r["new"] < min(0, r["old"]) - 1e-8 for r in pairs
                            ),
                            "protected": x["tp_loss"] == 0,
                            "budget": x["over"] == 0,
                        }
                        tabs["acceptance"].append(
                            dict(**k, against=arm, **gates, passed=all(gates.values()))
                        )
    roll = loadcsv(dest / "rolling.csv")
    require(
        len(roll) == 3534
        and len(tabs["accounts"]) == 27
        and len(tabs["acceptance"]) == 24
    )
    roll.extend(r for r in loadcsv(rolling / "rolling.csv") if r["arm"] == "guard")
    months = group(
        [r for r in loadcsv(waits / "months.csv") if r["arm"] == "guard"]
        + tabs["months"]
    )
    tabs["summary"] = list(bootstrap(roll, months, ("guard", "clock")))
    for k, rows in tabs.items():
        export(dest / (k + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
