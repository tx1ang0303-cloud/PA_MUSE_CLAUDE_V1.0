"""Book diagnostics on prespecified legs. Keep reference quantities, stops, clocks and funding."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from depth_extract import DELAYS, trigger, verify_prints
from depth_guard import Budget, inspect
from depth_pricing import sweep, validate
from depth_sample import legs
from floor_probe import readplan
from verify_minute import require, same


def analyse(rec, plans, meta):
    r = rec["row"]
    p = plans[r["key"]]
    ct = float(meta[r["symbol"]]["ctVal"])
    verify_prints(r, rec["ticks"], ct)
    require(rec["trigger"] == trigger(r, rec["ticks"], p))
    is_entry = r["leg"] == "entry"
    d = int(p["side"]) * (1 if is_entry else -1)
    px, qty = map(float, (r["px"], r["qty"]))
    result = []
    for lag, shot in zip(DELAYS, rec["shots"], strict=True):
        validate(shot)
        require(shot["at"] == rec["trigger"] + lag)
        levels = shot["asks" if d == 1 else "bids"]
        available = math.fsum(q for x, q in levels if d * (x - px) <= 0)
        price = sweep(shot, d, qty)
        at_limit = sweep(shot, d, qty, px)
        require((at_limit is not None) == (available >= qty - 1e-10 * qty))
        gap = d * (price - px) / px * 10000 if price is not None else None
        status = (
            "covered" if at_limit is not None else "price" if not available else "size"
        )
        result.append(
            dict(
                key=r["key"],
                leg=r["leg"],
                market=r["market"],
                labels=r["labels"],
                symbol=r["symbol"],
                kind=r["kind"],
                time=int(r["time"]),
                share=float(r["share"]),
                qty=qty,
                limit=px,
                side=d,
                trigger=rec["trigger"],
                lag=lag,
                age=shot["at"] - shot["last"],
                price=price,
                bps=gap,
                top=levels[0][0],
                top_qty=levels[0][1],
                available=available,
                status=status,
            )
        )
    return result


def summarize(rows):
    e = [r for r in rows if r["leg"] == "entry"]
    x = [r for r in rows if r["leg"] != "entry"]
    ages = [r["age"] for r in rows]
    slips = [r["bps"] for r in x if r["bps"] is not None]
    return dict(
        n=len(rows),
        entries=len(e),
        exits=len(x),
        covered=sum(r["status"] == "covered" for r in e),
        price=sum(r["status"] == "price" for r in e),
        size=sum(r["status"] == "size" for r in e),
        stale=sum(t > 1000 for t in ages),
        median_age=median(ages) if ages else None,
        max_age=max(ages, default=None),
        exit_worse=sum(x > 1e-8 for x in slips),
        beyond_five=sum(x > 5 + 1e-8 for x in slips),
        max_adverse=max(slips, default=None),
        missing=len(x) - len(slips),
    )


def marks(t, lag, shots, meta, strict, guard=None):
    # Paired price sensitivity, not a dynamic account. Rejected intents stay in the denominator.
    fills = []
    rejected = False
    stale = False
    exit_stale = False
    mult = float(meta[t["symbol"]]["ctVal"])
    raw = []
    filled = []
    side = int(t["side"])
    qty = float(t["qty"])
    ratio = 1.0
    budget = None
    if guard is not None:
        shot = shots[t["key"], "entry", lag]
        before = Budget(
            t["key"], qty, float(t["risk"]), float(t["margin"]), verified=True
        )
        budget = inspect(
            guard,
            before,
            meta[t["symbol"]],
            shot,
            shot["at"],
            shot["at"] - lag,
            owner="system",
        )
        if budget is None:
            rejected = True
        else:
            ratio = budget.qty / qty
            require(
                0 < ratio <= 1
                and budget.risk <= before.risk
                and budget.margin <= before.margin
            )
    for leg, when, px, w in legs(t):
        s = shots[t["key"], leg, lag]
        q = float(t["qty"]) * w
        d = side if leg == "entry" else -side
        require(when * 1000 <= s["at"] - lag < (when + 60) * 1000)
        stale_here = s["at"] - s["last"] > 1000
        if leg == "entry":
            stale = stale_here
            if (strict and stale) or s["at"] >= (int(t["signal"]) + 900) * 1000:
                rejected = True
        else:
            exit_stale |= stale_here
        raw.append((d, px, q))
        price = sweep(s, d, q * ratio, px if leg == "entry" else None)
        if leg == "entry" and budget:
            same(price, budget.price)
        if price is None:
            if leg == "entry":
                rejected = True
            elif not rejected:
                raise ValueError("no depth for an exit " + t["key"])
        filled.append((d, price, q))
    info = dict(
        key=t["key"],
        lag=lag,
        strict=int(strict),
        entry_stale=int(stale),
        exit_stale=int(exit_stale),
        rejected=int(rejected),
        risk=float(t["risk"]),
    )
    info.update(
        qty=0 if rejected else (budget.qty if budget else qty),
        reduced=int(not rejected and ratio < 1),
        reserved=budget.risk if budget else None,
        margin=budget.margin if budget else None,
    )
    for name, fee in [("net", 0.0007), ("stress", 0.0014)]:

        def amount(rows):
            return -mult * math.fsum((d + fee) * px * q for d, px, q in rows) - float(
                t["carry_r"]
            ) * float(t["risk"])

        same(t[name], amount(raw))
        info["original_" + name] = float(t[name])
        info[name] = 0.0 if rejected else amount(filled) * ratio
        info["missed_" + name] = -float(t[name]) if rejected else 0.0
        info["price_" + name] = 0.0 if rejected else info[name] - float(t[name])
    info["excess"] = int(info["stress"] < -info["risk"] - 1e-8)
    info["resized_excess"] = int(
        budget is not None and info["stress"] < -budget.risk - 1e-8
    )
    return info


def impact(rows):
    keys = [
        "original_net",
        "original_stress",
        "net",
        "stress",
        "price_net",
        "price_stress",
        "missed_net",
        "missed_stress",
        "excess",
        "resized_excess",
        "rejected",
        "entry_stale",
        "exit_stale",
        "reduced",
    ]
    return dict(n=len(rows), **{k: math.fsum(r[k] for r in rows) for k in keys})


def study(src, depth, ledgers, out):
    out.mkdir()
    plans = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    meta = json.loads((src / "specs.json").read_text())
    data = json.loads(depth.read_text())
    audit = []
    shots = {}
    require(len(data) == len({(r["row"]["key"], r["row"]["leg"]) for r in data}) == 278)
    for rec in data:
        r = rec["row"]
        audit.extend(analyse(rec, plans, meta))
        for lag, shot in zip(DELAYS, rec["shots"], strict=True):
            shots[r["key"], r["leg"], lag] = shot
    export(out / "depth_audit.csv", audit)
    result = {}
    for lag in DELAYS:
        rows = [r for r in audit if lag == r["lag"]]
        result[lag] = {
            k: summarize([r for r in rows if k in r["labels"]])
            for k in ("thin", "stock", "G", "control")
        }
        result[lag]["all"] = summarize(rows)
        result[lag]["extreme"] = summarize([r for r in rows if r["share"] > 1])
        for name in (
            "G26_shared",
            "all_base",
            "all_mirror",
            "all_shared",
            "all_inside",
            "all_aligned",
            "all_supported",
        ):
            trades = [
                r
                for r in loadcsv(ledgers / (name + ".csv"))
                if name == "G26_shared" or r["market"] == "stock"
            ]
            for variant in ("", "_fresh", "_guard"):
                rows = [
                    marks(
                        r,
                        lag,
                        shots,
                        meta,
                        variant != "",
                        readplan(plans[r["key"]]) if variant == "_guard" else None,
                    )
                    for r in trades
                ]
                key = name + variant
                export(out / (key + "_" + str(lag) + ".csv"), rows)
                result[lag][key] = impact(rows)
    (out / "impact.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    print(result[250]["all"], result[250]["extreme"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "depth", "ledgers", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    study(a.src, a.depth, a.ledgers, a.out)
