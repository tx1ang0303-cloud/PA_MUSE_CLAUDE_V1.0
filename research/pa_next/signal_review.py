"""Independent PA44 comparison of bars, account gates, losses and missed profits."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from math import fsum
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from payoff_study import ranking
from protect_review import ledger, select, total
from protect_study import SAMPLES
from recent_inputs import END, SHIFT
from signal_inputs import VARIANTS, collection
from verify_minute import require, same


def valid(p, prior, cur):
    """Price geometry in signed prices, separately priced fee and risk legs."""

    def transform(bar):
        o, h, l, c = [D(str(val)) * p.side for val in bar[1:5]]
        return o, max(h, l), min(h, l), c

    o, h, l, c = transform(cur)
    _, old_top, old_low, last = transform(prior)
    width = h - l
    if width <= 0 or c <= max(o, last) or 4 * c < 3 * h + l:
        return False
    if max(2 * (c - o), 3 * (o - l)) < width:
        return False
    if c <= old_top and 2 * max(D(0), min(old_top, h) - max(old_low, l)) > width:
        return False
    x, sl, u, v = (D(str(r)) for r in (p.entry, p.stop, p.partial, p.target))
    a = x + p.side * x / 2000
    s = sl - p.side * x / 1000
    loss = p.side * (x - s) + 14 * (x + s) / 10000
    proceeds = [p.side * (y - a) - 19 * (y + a) / 10000 for y in (u, v)]
    return 2 * proceeds[0] >= loss and proceeds[1] >= loss


def bar_audit(src, sample, tape, db, screen):
    folders = (
        [src / "input"]
        if sample == "rolling"
        else [
            src / "data" / n
            for n in (
                ("reserve",) if sample == "reserve" else ("inputs", "extra", "broad")
            )
        ]
    )
    universe = set()
    hits = set()
    for folder in folders:
        with np.load(folder / "frames.npz") as z:
            frames = dict(z)
        for r in loadcsv(folder / "signals.csv"):
            p = ranking(r, "floor")
            if sample == "rolling" and p.end < SHIFT:
                continue
            universe.add(p.key)
            if not int(r["coverage"]) or r["family"] == "counter":
                continue
            if sample == "rolling" and (p.exit_by or p.end + 259200) >= END:
                continue
            a = frames[r["period"] + "_" + p.symbol]
            pos = np.flatnonzero(a[:, 0] == p.end)
            require(len(pos) == 1 and pos[0] > 0)
            prev, x = a[pos[0] - 1 : pos[0] + 1]
            data = tape.prices(r["period"], p.symbol)[0]
            j = data[:, 0].searchsorted(p.end - 900)
            m = data[j : j + 15]
            require(np.array_equal(m[:, 0], np.arange(p.end - 900, p.end, 60)))
            if min(prev[5], x[5], min(m[:, 5])) <= 0:
                continue
            if x[4] != m[-1, 4] or x[2] < max(m[:, 2]) or x[3] > min(m[:, 3]):
                continue
            if valid(p, prev, x):
                hits.add(p.key)
    require(len(universe) == len(screen) and universe == {r["key"] for r in screen})
    require(hits == {r["key"] for r in screen if r["reason"] == "eligible"})
    for r in db.reversals:
        p = db.plans[r["key"]]
        a = tape.prices(db.series[p.key], p.symbol)[0]
        i = a[:, 0].searchsorted(p.end - 1800)
        m = a[i : i + 30]

        def bar(u):
            return [0, u[0, 1], u[:, 2].max(), u[:, 3].min(), u[-1, 4]]

        ok = min(m[:, 5]) > 0 and valid(p, bar(m[:15]), bar(m[15:]))
        require(ok == (r["reversal"] == "eligible"))


def analyze(src, data, out):
    out.mkdir()
    gates = []
    market = []
    coverage = []
    stock = []
    observed = []
    totals = defaultdict(int)
    for sample in SAMPLES:
        folder = data / sample

        def read(name, folder=folder):
            return loadcsv(folder / (name + ".csv"))

        acc, states, trades, plans, signals, screen = [
            read(x)
            for x in ("accounts", "starts", "trades", "plans", "eligible", "screen")
        ]
        for k, v in (
            ("accounts", acc),
            ("starts", states),
            ("trades", trades),
            ("plans", plans),
            ("signals", signals),
            ("screen", screen),
        ):
            totals[k] += len(v)
        by_key = defaultdict(list)
        for row in read("paths"):
            by_key[row["variant"], row["trial"]].append(float(row["nav"]))
        with collection(src, sample) as (tape, db, _bounds, begin):
            bar_audit(src, sample, tape, db, screen)
            require(
                len(acc) == len(VARIANTS) * 6 and len(states) == len(acc) * len(begin)
            )
            for x in trades:
                ledger(x, tape, db)
            for y in signals:
                k = y["key"]
                if not int(y["trigger"]):
                    continue
                e = db.events["bounce"][k]
                observed.append(
                    {
                        "sample": sample,
                        "key": k,
                        "market": y["market"],
                        "signal": y["signal"],
                        "source": y["type"],
                        "reversal": y["reversal"],
                        "gross": e["gross_r"],
                        "charged": 2 * e["cost_r"],
                        "funding": e["carry_r"],
                        "net": e["stress_r"],
                    }
                )
            for m in ("crypto", "stock"):
                a = select(screen, market=m)
                b = select(signals, market=m, type="direct")
                z = select(signals, market=m, type="bounce")
                coverage.append(
                    {
                        "sample": sample,
                        "market": m,
                        "parents": len(a),
                        "excluded": sum(
                            x["reason"] in ("censored", "coverage") for x in a
                        ),
                        "shape": sum(x["reason"] == "eligible" for x in a),
                        "liquid": len(b),
                        "trigger": int(total(b, "trigger")),
                        "reversals": len(z),
                        "filtered": sum(x["reversal"] == "eligible" for x in z),
                    }
                )
            for trial in ("base", "runner_cap"):
                (check,) = select(acc, variant="reference", trial=trial, fee=14)
                prior = {
                    t["key"]: float(t["net"])
                    for t in select(trades, trial=trial, variant="reference", fee=14)
                }
                for variant in VARIANTS:
                    tag = {"sample": sample, "variant": variant, "trial": trial}
                    rows = select(acc, **tag)
                    (main,) = select(rows, fee=14)
                    nav = np.array(by_key[variant, trial])
                    same(nav[-1] - 500, main["net"])
                    same(max(np.maximum.accumulate(nav) - nav), main["dd_cash"])
                    for entry in rows:
                        bps = entry["fee"]
                        q = select(trades, fee=bps, **tag)
                        r = select(states, fee=bps, **tag)
                        require(len(r) == len(begin) and len(q) == int(entry["n"]))
                        same(
                            sum(float(w["net"]) > 0 for w in r),
                            entry["positive_starts"],
                        )
                        same(total(q, "net"), entry["net"])
                        require(
                            all(
                                float(x["max_single"]) <= 0.00250001
                                and float(x["max_total"]) <= 0.01250001
                                and int(x["slots"]) <= 5
                                for x in r
                            )
                        )
                        if bps == "14":
                            same(
                                sum(
                                    float(x["peak"]) > 1e-8 and float(x["net"]) < 0
                                    for x in q
                                ),
                                entry["positive_to_loss"],
                            )
                    orders = select(plans, **tag)
                    t = select(trades, fee=14, **tag)
                    require(
                        len(orders)
                        == int(main["signals"])
                        == len({x["parent"] for x in orders})
                        == len({(x["symbol"], x["signal"]) for x in orders})
                    )
                    filled = {x["key"]: x for x in t}
                    require(
                        {x["key"] for x in orders if int(x["filled"])} == set(filled)
                    )
                    for x in orders:
                        if x["status"] == "too_small":
                            require(float(x["cap"]) < float(x["min_amount"]) + 1e-8)
                        if int(x["filled"]):
                            same(x["net"], filled[x["key"]]["net"])
                            require(
                                float(filled[x["key"]]["margin"])
                                <= float(x["cap"]) + 1e-8
                            )
                        if x["market"] == "stock":
                            stock.append(x)
                    for m in ("crypto", "stock"):
                        a = select(orders, market=m)
                        h = select(t, market=m)
                        gross = fees = carry = 0.0
                        for x in h:
                            u = float(x["units"])
                            take = int(x["trim"]) or int(x["first"])
                            px = float(x["final_px"])
                            if take:
                                px = (
                                    px
                                    + float(
                                        x["trim_px"] if int(x["trim"]) else x["half"]
                                    )
                                ) / 2
                            entry = float(x["entry"])
                            gross += int(x["side"]) * (px - entry) * u
                            fees += (px + entry) * u * 0.0014
                            _, rates = tape.prices(db.series[x["key"]], x["symbol"])
                            minutes = tape.prices(db.series[x["key"]], x["symbol"])[0]
                            i, j = rates[:, 0].searchsorted(
                                [int(x["entry_time"]) + 1, int(x["exit_end"])]
                            )
                            for stamp, v in rates[i:j]:
                                op = minutes[minutes[:, 0].searchsorted(stamp), 1]
                                carry += (
                                    v
                                    * op
                                    * u
                                    * int(x["side"])
                                    * (0.5 if take and stamp > take else 1.0)
                                )
                        same(gross - fees - carry, total(h, "net"))
                        market.append(
                            dict(
                                **tag,
                                market=m,
                                plans=len(a),
                                trigger=int(total(a, "trigger")),
                                reserved=int(total(a, "reserved")),
                                small=sum(x["status"] == "too_small" for x in a),
                                fills=len(h),
                                wins=sum(float(x["net"]) > 0 for x in h),
                                gross=gross,
                                fees=fees,
                                carry=carry,
                                net=total(h, "net"),
                            )
                        )
                    if variant == "reference":
                        continue
                    selected = select(states, **tag)
                    new = {x["key"]: float(x["net"]) for x in t}
                    omitted = prior.keys() - new.keys()
                    lost_profit = fsum(max(0.0, prior[k]) for k in omitted)
                    avoided = fsum(max(0.0, -prior[k]) for k in omitted)
                    changed = fsum(new[k] - prior[k] for k in new.keys() & prior.keys())
                    added = fsum(new[k] for k in new.keys() - prior.keys())
                    same(avoided - lost_profit + changed + added, main["delta"])
                    if variant == "child_limited":
                        require(new.keys() <= prior.keys())
                    expanded = sum(
                        net < min(prior.get(k, 0.0), 0.0) - 1e-8
                        for k, net in new.items()
                    )
                    same(expanded, main["worse"])

                    def n(k, r=main):
                        return float(r[k])

                    def b(k, r=check):
                        return float(r[k])

                    tests = {
                        "profitable": all(float(y["net"]) > 0 for y in rows),
                        "starts": n("positive_starts") == len(begin),
                        "confidence": n("lower") > 0,
                        "paired": n("paired_lower") > 0,
                        "markets": min(n("stock_less_best"), n("crypto_less_best")) > 0,
                        "floor": all(int(x["floor_breaks"]) == 0 for x in rows),
                        "first": all(int(x["first_loss"]) == 0 for x in rows),
                        "cash": n("back") <= 1e-8,
                        "green": n("positive_to_loss") == 0,
                        "improves": n("net") > b("net"),
                        "loss": n("debit") >= b("debit") - 1e-8,
                        "worst": n("worst") >= b("worst") - 1e-8,
                        "drawdown": n("dd") <= b("dd") + 1e-10,
                        "streak": n("streak") <= b("streak"),
                        "no_expansion": not any(
                            int(x["expanded"]) or int(x["versus_old"]) for x in selected
                        ),
                        "slip": n("extra_stop") > 0,
                    }
                    gates.append(
                        dict(
                            **tag,
                            net=n("net"),
                            missed=lost_profit,
                            saved=avoided,
                            common_delta=changed,
                            new_contribution=added,
                            expanded=expanded,
                            expansion_windows=sum(
                                int(x["versus_old"]) > 0 for x in selected
                            ),
                            failed=" ".join(k for k, v in tests.items() if not v),
                            financial_pass=all(tests.values()),
                        )
                    )
        print(sample, "verified", flush=True)
    for name, items in (
        ("coverage", coverage),
        ("gates", gates),
        ("market", market),
        ("stocks", stock),
        ("opportunities", observed),
    ):
        export(out / (name + ".csv"), items)
    print(
        dict(totals),
        "financial",
        sum(x["financial_pass"] for x in gates),
        "of",
        len(gates),
    )


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
