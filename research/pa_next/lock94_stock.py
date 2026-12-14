"""Exploratory market split after revealing the late results. No new budget."""

import sys
from collections import defaultdict
from pathlib import Path

from boost92_review import audit, group
from cluster89_post import Context
from compare import export
from edge93_audit import peak
from edge93_review import compare
from edge93_signal import Account, choose, delayed, draft
from lock94_audit import verify
from lock94_run import sources
from lock94_trade import Lock, check
from swing87_engine import policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_audit import inspect
from tranche90_run import select, totals
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def kind(p):
    require(p.m in ("stock", "crypto"))
    return "late" if p.m == "stock" else "bank"


def main(parent, folder, ref, dest):
    check()
    dest.mkdir()
    controls = group(ref, "accounts")
    trades = group(ref, "trades")
    fixed = group(ref, "fixed")
    tabs = defaultdict(list)
    for pool in ("original", "outside", "joint"):
        ctx = Context()
        for w, raw, d, specs, ideas, lo, hi, modes in sources(
            parent, folder / "snapshot", folder, pool
        ):
            ps = [
                draft(p, raw[p.s][0]) for p in select(ctx, w, ideas, lo, hi)["tandem"]
            ]
            rates = {s: dict(f) for s, (_, f) in d.items()}
            entries = choose(ps, raw, specs, hi, "bank")
            for m, kw in modes.items():
                opts = dict(kw)
                plans = (
                    [q for p in entries if (q := delayed(p, raw[p.s][0], hi))]
                    if opts.pop("delay", 0)
                    else entries
                )
                key = (pool, w, m, "bank")
                ctrl = controls[key][0]
                require(len(plans) == int(ctrl["sent"]))
                h = {"pool": pool, "window": w, "mode": m, "arm": "stock20"}

                def create(p, *args, sp=specs):
                    return Lock(p, *args, style=kind(p), specs=sp)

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
                        "arm": "late" if z["m"] == "stock" else "bank",
                    }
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
                comp = compare(out, trades[key], h)
                close(
                    row["net"] - float(ctrl["net"]),
                    comp["shared_change"] + comp["added"] - comp["removed"],
                )
                delta = {
                    f"change_{k}": row[k] - float(ctrl[k])
                    for k in ("net", "back", "dd", "worst", "stock_net", "crypto_net")
                }
                values = [{"month": k, "net": str(v)} for k, v in mo.items()]
                stab, monthly = audit(
                    (pool, w, m, "stock20"),
                    strings(row),
                    out,
                    [strings(z) for z in b.days],
                    values,
                )
                tabs["stability"].append(stab)
                tabs["months"].extend(monthly)
                tabs["accounts"].append(h | row | delta)
                tabs["pairs"].append(comp)
                tabs["trades"].extend(h | z for z in b.trades)
                tabs["orders"].extend(
                    h | {"base": "", "risk": "", "reserve": "", "nominal": ""} | z
                    for z in b.log
                )
                if key in fixed:
                    pair = {
                        (r["s"], r["initial"]): r
                        for k, market in (("late", "stock"), ("bank", "crypto"))
                        for r in fixed[(*key[:3], k)]
                        if r["m"] == market
                    }
                    require(len(pair) == len(trades[key]))
                    impact = compare(out, list(pair.values()), h)
                    tabs["rotation"].append(impact)
        print(pool, flush=True)
    for n, v in tabs.items():
        export(dest / (n + ".csv"), v)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
