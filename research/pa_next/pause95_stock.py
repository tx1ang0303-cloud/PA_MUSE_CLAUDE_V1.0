"""Stock-only follow-up after observing the pause results. No new budget."""

import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

from boost92_review import audit, group
from compare import export
from edge93_audit import peak
from edge93_signal import Account, Entry
from floor72_run import MAIN, MINUTE
from lock94_audit import verify
from lock94_trade import Lock
from pause95_audit import first_touch
from pause95_review import compare
from pause95_signal import PAUSES, check
from swing87_engine import policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_audit import inspect
from tranche90_run import totals
from triangle88_minute import load
from value75_panel import panel
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run

ARMS = ("bank", "stock20", "flag", "layer", "extra")


def include(p, arm):
    if p.source not in PAUSES:
        return True
    if p.m != "stock":
        return False
    return (
        p.source == "flip_ii"
        and arm in ("flag", "layer", "extra")
        or p.source == "flip_ioi"
        and arm == "extra"
    )


def unpack(row):
    def parse(f):
        if f.type == bool:
            require(row[f.name] in ("True", "False"))
            return row[f.name] == "True"
        return f.type(row[f.name])

    return Entry(**{f.name: parse(f) for f in fields(Entry)})


def main(parent, folder, ref, dest):
    check()
    dest.mkdir()
    controls, trades, days, signals = [
        group(ref, k) for k in ("accounts", "trades", "days", "signals")
    ]
    tabs = defaultdict(list)
    for pool in ("original", "outside", "joint"):
        raw, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", pool)
        minutes = None
        keys = [k for k in controls if k[0] == pool and k[-1] == "bank"]
        for key in keys:
            _, w, m, _ = key
            ctrl = controls[key][0]
            lo = int(days[key][0]["t"]) - 86400
            hi = int(days[key][-1]["t"])
            whole = [unpack(r) for r in signals[(*key[:3], "turn")]]
            require(
                [p for p in whole if p.source not in PAUSES]
                == [unpack(r) for r in signals[key]]
            )
            if "minute" in m and minutes is None:
                minutes = load(parent, folder / "minutes", raw, whole)
            d = minutes if "minute" in m else raw
            opts = dict((MAIN | MINUTE)[m])
            opts.pop("delay", None)
            rates = {s: dict(f) for s, (_, f) in d.items()}
            for arm in ARMS:
                plans = [p for p in whole if include(p, arm)]
                active = arm in ("stock20", "layer", "extra")
                h = {"pool": pool, "window": w, "mode": m, "arm": arm}

                def create(p, *args, sp=specs, use=active):
                    return Lock(
                        p,
                        *args,
                        style="late" if use and p.m == "stock" else "bank",
                        specs=sp,
                    )

                b = run(
                    plans,
                    d,
                    specs,
                    rates,
                    policy("clock", plans, opts),
                    lo,
                    hi,
                    trade_type=create,
                    book_type=Account,
                )
                log = [strings(z) for z in b.log]
                checked_decisions(
                    [strings(z) for z in b.decisions.values()],
                    log,
                    {(p.s, p.t): p for p in plans},
                    opts,
                    d,
                    hi,
                )
                orders(log, len(b.trades))
                for z in b.trades:
                    s = z["s"]
                    r = {
                        **strings(z),
                        "mode": m,
                        "arm": "late" if active and z["m"] == "stock" else "bank",
                    }
                    if r["source"] in PAUSES:
                        first_touch(r, d[s][0])
                    verify(r, d[s], float(specs[s]["tickSz"]))
                    peak(r, *d[s])
                    inspect({**r, "arm": "brake_bank"}, specs[s], raw[s][0], d[s], {})
                    z["gain"] = z["change"] = 0.0
                row, mo = totals(b)
                if "minute" in m:
                    require(not row["gaps"] and not b.reasons["gap"])
                for z in b.trades:
                    del z["gain"], z["change"]
                del row["retained"], row["gained"]
                row["positive_loss"] = sum(
                    z["peak"] > 1e-8 and z["net"] < -1e-8 for z in b.trades
                )
                out = [strings(z) for z in b.trades]
                comp = h | compare(
                    out, trades[key], [strings(v) for v in b.days], days[key]
                )
                if arm == "bank":
                    for r1, r2 in zip(out, trades[key], strict=True):
                        require(all(r1[q] == r2[q] for q in r1 if q != "locks"))
                    close(row["dd"], float(ctrl["dd"]))
                close(
                    row["net"] - float(ctrl["net"]),
                    comp["common_delta"] + comp["new_net"] - comp["lost_net"],
                )
                delta = {
                    f"change_{k}": row[k] - float(ctrl[k])
                    for k in ("net", "back", "dd", "worst", "stock_net", "crypto_net")
                }
                values = [{"month": k, "net": str(v)} for k, v in mo.items()]
                stab, monthly = audit(
                    (pool, w, m, arm),
                    strings(row),
                    out,
                    [strings(z) for z in b.days],
                    values,
                )
                tabs["stability"].append(stab)
                tabs["days"].extend(h | z for z in b.days)
                tabs["months"].extend(monthly)
                tabs["accounts"].append(h | row | delta)
                tabs["pairs"].append(comp)
                tabs["trades"].extend(h | z for z in b.trades)
                tabs["orders"].extend(
                    h | {"base": "", "risk": "", "reserve": "", "nominal": ""} | z
                    for z in b.log
                )
        print(pool, flush=True)
    for n, v in tabs.items():
        export(dest / (n + ".csv"), v)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
