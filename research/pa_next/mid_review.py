"""Rebuild pre-sale triggers, liquidation values, fixed-lot comparisons and gates offline."""

import sys
from collections import Counter, defaultdict
from decimal import ROUND_CEILING
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from mid_study import FEES, MODES, SAMPLES, SETS
from protect_review import ledger, select, total
from signal_inputs import collection
from verify_minute import require, same


def dec(v):
    return D(str(v))


def timeline(x, tape, db):
    """Separate cash reconstruction. split is the first sale, never a mere touch."""
    sym = x["symbol"]
    p = db.plans[x["key"]]
    raw, rates = tape.prices(db.series[p.key], sym)
    start, finish = int(x["entry_time"]), int(x["exit_end"])
    i, j = raw[:, 0].searchsorted([start, finish])
    a, b = rates[:, 0].searchsorted([start + 1, finish])
    funding = dict(rates[a:b])
    q = float(x["units"])
    f = int(x["fee"]) / 10000
    sale = int(x["first"]) or int(x["trim"])
    typ = "profit" if int(x["first"]) else "defence" if sale else "none"
    cash = -q * float(x["entry"]) * f
    pre = post = 0.0
    green = 0
    first_side = "never"
    for t, op, _, _, c, vol in raw[i:j]:
        cash -= p.side * q * op * funding.get(t, 0.0)
        if t == sale:
            px = float(x["half"] if typ == "profit" else x["trim_px"])
            q /= 2
            cash += q * (p.side * (px - float(x["entry"])) - f * px)
        px = float(x["final_px"]) if t == finish - 60 else c
        eq = cash + q * (p.side * (px - float(x["entry"])) - f * px)
        later = sale and t >= sale
        if eq > 1e-8 and not green:
            green = int(t) + 60
            first_side = "after" if later else "before"
        if later:
            post = max(post, eq)
        else:
            pre = max(pre, eq)
    same(eq, x["net"])
    same(max(pre, post), x["peak"])
    red = int(green and eq < 0)
    return {
        **{
            f: x[f]
            for f in (
                "sample",
                "variant",
                "trial",
                "key",
                "symbol",
                "market",
                "entry_time",
                "net",
                "risk",
            )
        },
        "sale": typ,
        "sale_time": sale,
        "first_green": green,
        "green_stage": first_side,
        "before_peak": pre,
        "after_peak": post,
        "green_loss": red,
        "giveback": max(0, max(pre, post) - max(0, eq)),
    }


def verify_event(e, rows, tape, db):
    """Check affordability as proceeds at the stop and one tick below, without calling the strategy."""
    k = e["key"]
    p = db.plans[k]
    mode = e["trial"]
    trades, f = tape.prices(db.series[k], p.symbol)
    start, end = int(e["entry_time"]), int(e["exit_end"])
    cut = int(e["first"]) or int(e["trim"]) or end - 60
    step = dec(tape.meta[p.symbol]["tickSz"])
    d = p.side
    x = dec(e["entry"])
    distance = d * (dec(p.partial) - x)
    i, j = trades[:, 0].searchsorted([start, cut])
    a, b = f[:, 0].searchsorted([start - 28800, end])
    rates = dict(f[a:b])
    steps = {int(r["time"]): r for r in rows}
    require(len(steps) == len(rows) == int(e["moved"]))
    first = recover = lock = quarter = fail = market = 0
    prev = None
    debit = 0.0
    fast = mode == "mid_immediate"
    fee = D(".0014" if fast else ".0019")
    slip = D(0) if fast else dec(p.entry) * D(".0005")
    prior_stop = dec(p.stop)
    for t, op, h, l, c, vol in trades[i:j]:
        t = int(t)
        if t > start:
            debit += rates.get(t, 0.0) * op * d
        u = t + 60
        if vol <= 0:
            continue
        hour = u - u % 3600
        reserve = (
            p.entry
            * max(
                [0.0]
                + [
                    d * rates.get(hr, 0.0)
                    for hr in range(hour - 7 * 3600, hour + 1, 3600)
                ]
            )
            if u - hour >= 2700
            else 0.0
        )
        charges = dec(max(0.0, debit)) + dec(reserve) + slip
        y = dec(c)
        gain = d * (y - x)
        green = gain > D(".0014") * (x + y) + dec(debit)
        # Best allowable stop one tick below (long) or above (short) the last quote.
        within = (d * y / step).to_integral_value(rounding="ROUND_FLOOR") - 1
        candidate = d * within * step
        enough = d * (candidate - x) >= fee * (candidate + x) + charges
        if not lock:
            if mode == "mid_reclaim":
                if green and not first:
                    first = u
                if first and not recover and u % 900 == 0 and not green:
                    recover = u
                if recover and recover < u and enough:
                    lock = u
            elif enough and (fast or gain >= distance / 2):
                lock = u
            elif (
                mode == "mid_failure"
                and prev
                and prev[0] == t
                and prev[1]
                and d * (c - prev[2]) < 0
            ):
                lock = fail = u
                if not enough:
                    market = u
            elif (
                mode == "mid_stair" and enough and gain >= distance / 4 and not quarter
            ):
                quarter = u
        prev = (u, green, l if d > 0 else h)
        if u in steps:
            r = steps.pop(u)
            same(r["mark"], c)
            same(r["paid"], debit)
            same(r["reserve"], reserve)
            level = dec(r["level"])
            require(level % step == 0)

            def proceeds(z, baseline=x, direction=d, cost=fee, fees=charges):
                return direction * (z - baseline) - cost * (z + baseline) - fees

            require(
                proceeds(level) >= D("-1e-19")
                and proceeds(level - d * step) < D("1e-19")
            )
            proposed = y if market else level if lock else (level + dec(p.stop)) / 2
            target = (
                d
                * (d * proposed / step).to_integral_value(rounding=ROUND_CEILING)
                * step
            )
            require(
                (quarter or lock)
                and dec(r["new"]) == target
                and d * (target - dec(r["old"])) > 0
                and d * (dec(r["old"]) - prior_stop) >= 0
            )
            if d * (target - y) >= 0:
                require(e["reason"] == "crossed_guard")
            else:
                prior_stop = target
    require(not steps)
    for name, value in zip(
        ("green_at", "retrace", "lock", "quarter", "failure", "market_exit"),
        (first, recover, lock, quarter, fail, market),
        strict=True,
    ):
        if int(e[name]) != value:
            raise ValueError((k, mode, name, e[name], value))
    if market:
        idx = trades[:, 0].searchsorted(market)
        while not trades[idx, 5]:
            idx += 1
        require(e["reason"] == "crossed_guard" and trades[idx, 0] + 60 == end)
        same(trades[idx, 1], e["final_px"])


def periods(root, prior):
    controls = {
        (r["variant"], r["months"], r["start"]): r
        for r in loadcsv(prior / "all/periods.csv")
        if r["trial"] == "runner_cap"
    }
    raw = loadcsv(root / "all/periods.csv")
    require(len(raw) == len(SETS) * (1 + len(MODES)) * 114)
    ans = []
    for variant in SETS:
        for trial in ("runner_cap", *MODES):
            for months, n in [(1, 56), (3, 50)]:
                rows = select(raw, variant=variant, trial=trial, months=months)
                require(len(rows) == len({r["start"] for r in rows}) == 59 - months)
                z = []
                for r in rows:
                    b = controls[variant, r["months"], r["start"]]
                    require(
                        (r["days_missing"], r["end"]) == (b["days_missing"], b["end"])
                    )
                    if trial == "runner_cap":
                        for k in ("net", "n", "open_count", "dd", "stock"):
                            same(r[k], b[k])
                    if not int(r["days_missing"]):
                        z.append(r)
                vals = [float(x["pct"]) for x in z]
                require(len(vals) == n)
                ans.append(
                    {
                        "variant": variant,
                        "trial": trial,
                        "months": months,
                        "n": n,
                        "wins": sum(x > 1e-9 for x in vals),
                        "losses": sum(x < -1e-9 for x in vals),
                        "idle": sum(int(x["n"]) == 0 for x in z),
                        "worst": min(vals),
                        "best": max(vals),
                        "median": median(vals),
                        "mean": fsum(vals) / n,
                        "above20": sum(x >= 20 for x in vals),
                        "open": sum(int(x["open_count"]) for x in z),
                    }
                )
    return ans


def loss_stages(rows):
    counts = Counter(x["green_stage"] for x in rows if int(x["green_loss"]) == 1)
    require(set(counts) <= {"before", "after"})
    return counts["before"], counts["after"]


def audit(src, prior, root, dest):
    dest.mkdir()
    horizon = periods(root, prior)
    export(dest / "months.csv", horizon)
    stage, checks, summary = [], [], []
    totals = Counter()
    for sample in SAMPLES:
        names = (
            "accounts",
            "starts",
            "trades",
            "matched",
            "events",
            "orders",
            "proposals",
        )
        acc, states, trades, pairs, events, orders, proposals = [
            loadcsv(root / sample / (n + ".csv")) for n in names
        ]
        totals.update(
            {
                k: len(v)
                for k, v in zip(
                    names,
                    (acc, states, trades, pairs, events, orders, proposals),
                    strict=True,
                )
            }
        )
        caps = {}
        for o in orders:
            k = o["variant"], o["fee"], o["key"]
            if o["trial"] == "runner_cap":
                require(k not in caps)
                caps[k] = o
            else:
                old = caps[k]
                require(
                    old["signal"] == o["signal"]
                    and all(0 < float(o[x]) <= float(old[x]) for x in ("qty", "amount"))
                )
        grouped = defaultdict(list)
        for u in proposals:
            grouped[u["trial"], u["key"]].append(u)
        evt = {(e["trial"], e["key"]): e for e in events}
        require(len(evt) == len(events))
        with collection(src, sample) as (tape, db, _bounds, starts):
            for e in events:
                if e["trial"] != "runner_cap":
                    before = evt["runner_cap", e["key"]]
                    require(int(e["exit_end"]) <= int(before["exit_end"]))
                    verify_event(e, grouped.pop((e["trial"], e["key"]), []), tape, db)
            require(not grouped)
            for x in trades:
                ledger(x, tape, db)
                if x["fee"] == "14":
                    stage.append(timeline(x, tape, db))
            for variant in SETS:
                ref = {
                    fee: {
                        x["key"]: x
                        for x in select(
                            trades, variant=variant, trial="runner_cap", fee=fee
                        )
                    }
                    for fee in FEES
                }
                base = select(acc, variant=variant, trial="runner_cap", fee=14)[0]
                for trial in ("runner_cap", *MODES):
                    tag = {"variant": variant, "trial": trial}
                    rows = select(acc, **tag)
                    series = select(states, **tag)
                    require(
                        len(series) == len(starts) * len(FEES)
                        and len(rows) == len(FEES)
                    )
                    for x in rows:
                        fee = int(x["fee"])
                        data = select(trades, fee=fee, **tag)
                        require(len(data) == int(x["n"]))
                        same(total(data, "net"), x["net"])
                        same(
                            fsum(
                                float(z["net"]) for z in data if z["market"] == "stock"
                            ),
                            x["stock_net"],
                        )
                        same(
                            sum(
                                float(z["net"])
                                < min(0.0, float(ref[fee][z["key"]]["net"])) - 1e-8
                                for z in data
                            ),
                            x["worse"],
                        )
                    m = select(rows, fee=14)[0]
                    s = select(stage, sample=sample, **tag)
                    same(total(s, "green_loss"), m["positive_to_loss"])
                    same(total(s, "giveback"), m["giveback"])
                    for group in ("profit", "defence", "none"):
                        q = select(s, sale=group)
                        before, after = loss_stages(q)
                        summary.append(
                            dict(
                                sample=sample,
                                **tag,
                                sale=group,
                                n=len(q),
                                net=total(q, "net"),
                                giveback=total(q, "giveback"),
                                green_before=before,
                                green_after=after,
                            )
                        )
                    split = summary[-3:]
                    same(total(split, "n"), m["n"])
                    same(total(split, "net"), m["net"])
                    same(
                        total(split, "green_before") + total(split, "green_after"),
                        m["positive_to_loss"],
                    )
                    if trial == "runner_cap":
                        continue
                    fixed = select(pairs, **tag)
                    require(len(fixed) == sum(len(v) for v in ref.values()))
                    for z in fixed:
                        fee = int(z["fee"])
                        k = z["key"]
                        b = ref[fee][k]
                        e = evt[trial, k]
                        same(z["units"], b["units"])
                        same(z["original"], b["net"])
                        new = float(b["risk"]) * (
                            float(e["gross_r"])
                            - float(e["carry_r"])
                            - float(e["cost_r"]) * fee / 7
                        )
                        same(new, z["net"])
                        same(new - float(b["net"]), z["delta"])
                        same(
                            int(new < min(float(b["net"]), 0.0) - 1e-8), z["lost_more"]
                        )
                    samefee = select(fixed, fee=14)
                    delta = total(samefee, "delta")
                    saved = fsum(max(0.0, float(z["delta"])) for z in samefee)
                    lost = fsum(min(0.0, float(z["delta"])) for z in samefee)
                    same(saved + lost, delta)

                    def n(k, r=m):
                        return float(r[k])

                    def b(k, r=base):
                        return float(r[k])

                    blocks = select(horizon, **tag)
                    tests = {
                        "positive": all(n("net", r) > 0 for r in rows),
                        "starts": n("positive_starts") == len(starts),
                        "confidence": n("lower") > 0,
                        "paired": n("paired_lower") > 0,
                        "markets": min(n("stock_less_best"), n("crypto_less_best")) > 0,
                        "first": all(n("first_loss", r) == 0 for r in rows),
                        "floor": all(n("floor_breaks", r) == 0 for r in rows),
                        "cash": n("back") <= 1e-8,
                        "green": n("positive_to_loss") == 0,
                        "improves": n("net") > b("net"),
                        "losses": n("debit") >= b("debit") - 1e-8,
                        "worst": n("worst") >= b("worst") - 1e-8,
                        "drawdown": n("dd") <= b("dd") + 1e-10,
                        "streak": n("streak") <= b("streak"),
                        "no_expansion": not any(int(r["worse"]) for r in series),
                        "matched": not any(int(r["lost_more"]) for r in fixed),
                        "slip": n("extra_stop") > 0,
                        "complete_periods": (
                            sample != "all"
                            or all(int(r["wins"]) == int(r["n"]) for r in blocks)
                        ),
                    }
                    checks.append(
                        dict(
                            sample=sample,
                            **tag,
                            fixed_delta=delta,
                            improvements=saved,
                            reductions=lost,
                            quantity_effect=n("delta") - delta,
                            net=n("net"),
                            delta=n("delta"),
                            matched_worse=int(total(fixed, "lost_more")),
                            worse_restarts=sum(int(r["worse"]) > 0 for r in series),
                            restarts=len(series),
                            first_missed=sum(
                                int(r["old_first"]) > int(r["new_first"])
                                for r in samefee
                            ),
                            failed=" ".join(k for k, v in tests.items() if not v),
                            passed=all(tests.values()),
                        )
                    )
        print(sample, "verified", flush=True)
    for name, rows in (("timeline", stage), ("split", summary), ("gates", checks)):
        export(dest / (name + ".csv"), rows)
    print(dict(totals), "passed", sum(x["passed"] for x in checks), "of", len(checks))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
