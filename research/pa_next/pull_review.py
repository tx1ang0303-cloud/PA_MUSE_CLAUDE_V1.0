"""Audit candidate prices, causal activation, ledgers, replacement effects and gates."""

import json
import sys
from collections import Counter, defaultdict
from decimal import ROUND_FLOOR
from decimal import Decimal as D
from math import fsum
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import read
from opening_review import independent_cost, verify_all
from opening_study import MONTHS, POOLS
from protect_review import ledger, select, total
from pull_diagnosis import paired
from pull_paths import STYLES, labels, load
from pull_study import ORIGINAL
from recent_inputs import SHIFT
from verify_minute import require, same


def expected(p, signal, bars, tick, edge, method):
    """Signed decimal thresholds. Exclude bars invalidating a conditional order."""
    d = p.side
    x = lambda a: d * D(str(a))
    step = D(str(tick))
    raw = x(edge) + step if "edge" in method else (x(signal[2]) + x(signal[3])) / 2
    limit = (raw / step).to_integral_value(rounding=ROUND_FLOOR) * step
    if x(signal[4]) - limit < step or not x(p.stop) < limit < x(p.entry):
        return None
    rows = [
        (int(t), x(o), max(x(h), x(l)), min(x(h), x(l)), x(c))
        for t, o, h, l, c, v in bars
        if v > 0
    ]
    lag = 60 if method.endswith("_lag") else 0
    arm = p.end + lag
    if method.startswith("test_"):
        arm = 0
        for t, op, hi, lo, close in rows:
            if lo <= x(p.stop) or hi >= x(p.partial):
                break
            if close > x(p.entry):
                arm = t + 60 + lag
                break
    hit = 0
    if arm:
        for t, op, hi, lo, close in rows:
            if t < arm:
                if lo <= x(p.stop) or hi >= x(p.partial):
                    break
            elif op >= x(p.partial):
                break
            elif limit - lo >= step:
                hit = t
                break
            elif hi >= x(p.partial):
                break
    return float(d * limit), arm, hit


def audit_events(src, folder, raw, tape):
    with np.load(src / "sessions.npz") as z:
        bars = dict(z)
    rows = []
    for method in STYLES:
        state = json.loads((folder / (method + ".json")).read_text())
        require(set(state) <= raw.plans.keys())
        for k, p in raw.plans.items():
            a, f = tape.prices("range", p.symbol)
            tick = float(tape.meta[p.symbol]["tickSz"])
            if method == "trigger":
                exp = (p.entry, p.end, raw.pending[k].hit)
            else:
                prior = bars[p.symbol]
                i = prior[:, 0].searchsorted(p.end - 900)
                j = a[:, 0].searchsorted(p.end)
                require(prior[i, 0] == p.end - 900 and a[j, 0] == p.end)
                exp = expected(
                    p, prior[i], a[j : j + 15], tick, raw.table[k]["edge"], method
                )
            require((exp is None) == (k not in state))
            if not exp:
                continue
            value, arm, hit = exp
            node = state[k]
            pending = node["pending"]
            same(value, node["entry"])
            require(
                arm == node["arm"]
                and hit == pending["hit"]
                and bool(hit) == bool(node["events"])
            )
            require(pending["release"] == (hit + 60 if hit else p.expiry))
            if not hit:
                continue
            require(p.end <= arm <= hit < p.expiry)
            for mode in ("base", *labels(method)):
                e = node["events"][mode]
                end = e["exit_end"]
                require(
                    e["key"] == k
                    and hit == e["entry_time"] < end
                    and p.side * (e["stop"] - p.stop) >= 0
                )
                require(
                    not (e["first"] and e["trim"])
                    and e["initial_stop"] == p.stop
                    and e["half"] == p.partial
                    and e["target"] == p.target
                )
                if method != "trigger":
                    same(value, e["entry"])
                if mode in ("fast", "halfway"):
                    for t, old, new, mark, level, paid, allowance in e["decisions"]:
                        require(
                            hit < t < end and p.side * (new - old) > 0 and t % 60 == 0
                        )
                        j = a[:, 0].searchsorted(t - 60)
                        same(a[j, 4], mark)
                        require(a[j, 0] == t - 60 and a[j, 5] > 0)
                        net = (
                            p.side * (level - e["entry"])
                            - 0.0014 * (level + e["entry"])
                            - max(0.0, paid)
                            - allowance
                        )
                        require(net >= -1e-9)
                        if mode == "fast" and t == e["lock"]:
                            require(p.side * (mark - level) >= tick - 1e-9)
                gross, paid = independent_cost({**e, "units": 1}, 14)
                start, stop = f[:, 0].searchsorted([hit + 1, end])
                sold = e["first"] or e["trim"]
                debit = fsum(
                    p.side
                    * rate
                    * a[a[:, 0].searchsorted(time), 1]
                    * (0.5 if sold and time > sold else 1.0)
                    for time, rate in f[start:stop]
                )
                for key, n in (
                    ("gross_r", gross),
                    ("cost_r", paid / 2),
                    ("carry_r", debit),
                ):
                    same(e[key] * e["unit"], n)
                if mode != "base":
                    rows.append(
                        {
                            "method": method,
                            "mode": mode,
                            "key": k,
                            "market": p.market,
                            "family": raw.table[k]["family"],
                            "rank": raw.table[k]["rank"],
                            "arm": arm,
                            "hit": hit,
                            "net_r": (gross - paid - debit) / e["unit"],
                            "gross_r": gross / e["unit"],
                            "fee_r": paid / e["unit"],
                        }
                    )
        print(method, len(state), "price and execution checked", flush=True)
    return rows


def fixed_lots(original, book, mode):
    e = book.events[mode]
    for k, r in original.items():
        before = float(r["net"])
        category = (
            "winner"
            if before > 0
            else "green"
            if float(r["peak"]) > 0
            else "never_green"
        )
        fresh = e.get(k)
        after = (
            0
            if not fresh
            else float(r["units"])
            * fresh["unit"]
            * (fresh["gross_r"] - 2 * fresh["cost_r"] - fresh["carry_r"])
        )
        yield {
            "key": k,
            "symbol": r["symbol"],
            "market": r["market"],
            "category": category,
            "original": before,
            "after": after,
            "delta": after - before,
            "not_filled": int(not fresh),
            "worse": int(after < min(before, 0) - 1e-8),
            "weaker": int(after < before - 1e-8),
            "rescued": int(before < 0 and after >= 0 and fresh is not None),
            "reason": fresh["reason"] if fresh else "none",
            "before_peak": float(r["peak"]),
            "lock": fresh.get("lock", 0) if fresh else 0,
        }


def checks(sample, label, cases, old, starts, periods):
    sel = lambda seq: next(r for r in seq if int(r["fee"]) == 14)
    r = sel(cases)
    val = lambda k: float(r[k])
    base = lambda k: float(sel(old)[k])
    tests = {
        "profitable": all(float(x["net"]) > 0 for x in cases),
        "restarts": all(float(x["net"]) > 0 for x in starts),
        "confidence": val("lower") > 0,
        "paired": val("paired_lower") > 0,
        "both_markets": min(val("stock_less_best"), val("crypto_less_best")) > 0,
        "first": all(int(x["first_loss"]) == 0 for x in starts),
        "floor": all(int(x["breaches"]) == 0 for x in starts),
        "cash": val("back") <= 1e-8,
        "green": val("positive_to_loss") == 0,
        "retained": val("giveback") <= 1e-8,
        "improves": val("net") > base("net"),
        "loss": val("debit") >= base("debit") - 1e-8,
        "worst": val("worst") >= base("worst") - 1e-8,
        "drawdown": val("dd") <= base("dd") + 1e-10,
        "streak": val("streak") <= base("streak"),
        "no_expansion": all(
            not int(x["worse"]) and not int(x["worse_same"]) for x in starts
        ),
        "slip": val("extra_stop") > 0,
        "periods": all(float(x["net"]) > 0 for x in periods),
    }
    return {
        "sample": sample,
        "variant": label,
        "net": r["net"],
        "passed": all(tests.values()),
        "failed": " ".join(k for k, v in tests.items() if not v),
        "origins": len(starts),
        "expanded": sum(int(x["worse"]) > 0 for x in starts),
    }


def review(src, folder, dest):
    dest.mkdir()
    raw = read(folder)
    rows = defaultdict(list)
    count = Counter()
    with StudyTape(src) as tape:
        verify_all(src, folder, raw, tape)
        rows["paths"] = audit_events(src, folder, raw, tape)
        databases = {method: load(folder, method, raw) for method in STYLES}
        for sample in POOLS:
            histories = defaultdict(list)
            accounts = defaultdict(list)
            windows = defaultdict(list)
            for fee in (14, 7, 19):
                d = folder / (sample + "_" + str(fee))

                def table(name, d=d, sample=sample, fee=fee):
                    items = loadcsv(d / (name + ".csv"))
                    count[name] += len(items)
                    require(
                        all(
                            x["sample"] == sample and int(x["fee"]) == fee
                            for x in items
                        )
                    )
                    return items

                ac, ts, orders, starts, weeks = map(
                    table, ("accounts", "trades", "orders", "starts", "weeks")
                )
                periods = table("periods") if sample != "recent" and fee == 14 else []
                plans = table("plans") if fee == 14 else []
                require(len(ac) == sum(len(labels(method)) for method in STYLES))
                base = {x["key"]: x for x in select(ts, variant=ORIGINAL)}
                for method in STYLES:
                    db = databases[method]
                    allowed = {
                        k
                        for k, p in db.plans.items()
                        if (int(db.table[k]["rank"]) > 12) == (sample == "reserve")
                        and (sample != "recent" or p.end >= SHIFT)
                    }
                    for mode in labels(method):
                        label = method + "_" + mode
                        tag = {"sample": sample, "variant": label, "fee": fee}
                        (account,) = select(ac, variant=label)
                        accounts[label].append(account)
                        z = select(ts, variant=label)
                        now = {r["key"]: r for r in z}
                        intents = select(orders, variant=label)
                        active = {r["key"]: r for r in intents}
                        require(
                            len(z) == len(now) == int(account["n"])
                            and len(intents) == len(active) == int(account["orders"])
                        )
                        require(
                            now.keys() <= active.keys() <= allowed
                            and len(allowed) == int(account["signals"])
                        )
                        if mode == "runner":
                            original = active
                            standard = now
                        else:
                            require(now.keys() <= standard.keys())
                            for k, r in active.items():
                                old = original[k]
                                require(
                                    old["signal"] == r["signal"]
                                    and float(r["qty"]) <= float(old["qty"])
                                    and float(r["amount"]) <= float(old["amount"])
                                )
                        for key, prior in [("worse", base), ("worse_same", standard)]:
                            same(
                                account[key],
                                sum(
                                    float(x["net"])
                                    < min(
                                        0.0,
                                        float(prior[k]["net"]) if k in prior else 0.0,
                                    )
                                    - 1e-8
                                    for k, x in now.items()
                                ),
                            )
                        same(account["common"], len(base.keys() & now.keys()))
                        same(account["new"], len(now.keys() - base.keys()))
                        same(account["missing"], len(base.keys() - now.keys()))
                        hist = select(starts, variant=label)
                        require(len(hist) == (1 if sample == "recent" else len(MONTHS)))
                        histories[label].extend(hist)
                        require(
                            all(
                                int(h["slots"]) <= 5
                                and float(h["max_single"]) <= 0.00250001
                                and float(h["max_total"]) <= 0.01250001
                                and int(h["breaches"]) == 0
                                for h in hist
                            )
                        )
                        same(total(z, "net"), account["net"])
                        same(total(select(weeks, variant=label), "net"), account["net"])
                        same(
                            int(account["positive_to_loss"]),
                            sum(
                                float(x["peak"]) > 1e-8 and float(x["net"]) < 0
                                for x in z
                            ),
                        )
                        same(
                            int(account["first"]), sum(bool(int(x["first"])) for x in z)
                        )
                        same(
                            int(account["first_loss"]),
                            sum(
                                bool(int(x["first"])) and float(x["net"]) < 0 for x in z
                            ),
                        )
                        for k, x in now.items():
                            e = db.events[mode][k]
                            for key in (
                                "entry_time",
                                "entry",
                                "first",
                                "trim",
                                "stop",
                                "exit_end",
                                "final_px",
                                "target",
                                "initial_stop",
                            ):
                                same(x[key], e[key])
                            same(float(x["units"]) * e["unit"], x["risk"])
                            ledger(dict(x, trial="runner"), tape, db)
                        if fee != 14:
                            continue
                        if label == "trigger_fast":
                            rows["protection"].extend(
                                dict(sample=sample, **z)
                                for z in paired(base, now, db.events[mode], tape)
                            )
                        diag = select(plans, variant=label)
                        require({r["key"] for r in diag} == allowed)
                        for field, keys in [("filled", now), ("reserved", active)]:
                            require(
                                {r["key"] for r in diag if int(r[field])} == keys.keys()
                            )
                        if sample != "recent":
                            horizon = select(periods, variant=label)
                            windows[label].extend(horizon)
                            for months, num in [(1, 27), (3, 25)]:
                                cases = select(horizon, months=months)
                                pcts = [float(r["pct"]) for r in cases]
                                require(
                                    len(cases) == num
                                    and len({r["start"] for r in cases}) == num
                                )
                                for r in cases:
                                    same(r["pct"], float(r["net"]) / 5)
                                rows["periods"].append(
                                    dict(
                                        **tag,
                                        months=months,
                                        positive=sum(x > 0 for x in pcts),
                                        negative=sum(x < 0 for x in pcts),
                                        flat=pcts.count(0),
                                        goal=sum(x >= 20 for x in pcts),
                                        best=max(pcts),
                                        worst=min(pcts),
                                        avg=fsum(pcts) / num,
                                    )
                                )
                        fixed = list(fixed_lots(base, db, mode))
                        rows["fixed"].extend(dict(**tag, **x) for x in fixed)
                        if label == ORIGINAL:
                            for x in fixed:
                                same(x["original"], x["after"])
                        rows["comparison"].append(
                            dict(
                                **tag,
                                net=account["net"],
                                fixed=total(fixed, "after"),
                                delta=total(fixed, "delta"),
                                saved=total(
                                    [r for r in fixed if r["category"] == "green"],
                                    "delta",
                                ),
                                won_change=total(
                                    [r for r in fixed if r["category"] == "winner"],
                                    "delta",
                                ),
                                missed=total(fixed, "not_filled"),
                                sizing=total(z, "net") - total(fixed, "after"),
                                added=total(
                                    [r for k, r in now.items() if k not in base], "net"
                                ),
                                removed=total(
                                    [r for k, r in base.items() if k not in now], "net"
                                ),
                            )
                        )
                        for market in ("stock", "crypto"):
                            part = select(z, market=market)
                            gross = fees = 0.0
                            for r in part:
                                g, f = independent_cost(r, fee)
                                gross += g
                                fees += f
                            carry = fsum(
                                db.events[mode][x["key"]]["carry_r"] * float(x["risk"])
                                for x in part
                            )
                            same(gross - fees - carry, total(part, "net"))
                            rows["markets"].append(
                                dict(
                                    **tag,
                                    market=market,
                                    n=len(part),
                                    net=total(part, "net"),
                                    gross=gross,
                                    fees=fees,
                                    carry=carry,
                                )
                            )
            for label, v in accounts.items():
                if label != ORIGINAL:
                    rows["gates"].append(
                        checks(
                            sample,
                            label,
                            v,
                            accounts[ORIGINAL],
                            histories[label],
                            windows[label],
                        )
                    )
            print(sample, "ledger checked", flush=True)
    for k, z in rows.items():
        export(dest / (k + ".csv"), z)
    print(
        dict(count),
        sum(x["passed"] for x in rows["gates"]),
        "passed of",
        len(rows["gates"]),
    )


if __name__ == "__main__":
    review(*map(Path, sys.argv[1:]))
