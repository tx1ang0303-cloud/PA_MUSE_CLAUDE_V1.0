"""Rebuild stop levels from raw minute data in signed ticks, plus independent cash checks."""

import json
from decimal import ROUND_CEILING
from decimal import Decimal as D
from math import fsum

from balance_study import StudyTape
from compare import export, loadcsv
from context_checks import realized
from opening_paths import read
from opening_review import independent_cost
from pair_paths import ARMS, FEES, PAIRS
from slice_review import check_path
from verify_minute import require, same


def audit_pair(p, e, raw, funding, tick, variant):
    d = p.side
    t0, t1 = e["entry_time"], e["exit_end"]
    i, j = raw[:, 0].searchsorted([t0, t1])
    bars = raw[i:j]
    require(t0 + 60 * len(bars) == t1 and bars[0, 0] == t0 and bars[-1, 5] > 0)
    a, b = funding[:, 0].searchsorted([t0 - 28800, t1])
    rates = dict(funding[a:b])
    sold = e["trim"] or e["first"]
    when = e["slice_time"]
    require(not (e["trim"] and e["first"]))
    require(not sold or t0 <= sold < t1)
    require(not when or when == e["trim"] and t0 < when < t1)
    cash, fee = independent_cost(dict(e, units=1), 7)
    paid = fsum(
        float(d * r * bars[int(t - t0) // 60, 1]) * (0.5 if sold and t > sold else 1)
        for t, r in rates.items()
        if t0 < t < t1
    )
    for x, k in (
        (cash, "gross_r"),
        (fee, "cost_r"),
        (paid, "carry_r"),
        (cash - fee - paid, "net_r"),
    ):
        same(x / e["unit"], e[k])
    h = D(str(tick))
    entry = D(str(e["entry"]))
    buffered = variant == "pair_buffer"
    cost = D(".0019" if buffered else ".0014")
    slip = D(str(p.entry)) * D(".0005") if buffered else D(0)

    def up(value):
        return (value / h).to_integral_value(rounding=ROUND_CEILING)

    logs = []
    lo = hi = None
    wait = None
    booked = 0.0
    missed = 0
    total = 0.0
    for stamp, op, high, low, c, volume in bars:
        t = int(stamp)
        if t > t0:
            total += float(d * op * rates.get(t, 0.0))
        if not volume:
            continue
        adverse = low if d == 1 else high
        if when and t == when:
            require(hi is not None and d * adverse <= float(hi * h))
            same(e["trim_px"] / tick, d * min(d * op, float(hi * h)) / tick)
            same(e["slice_px"], e["trim_px"])
        if t + 60 == t1:
            break
        end = t + 60
        hour = end - end % 3600
        debit = (
            p.entry
            * max(
                [0.0]
                + [float(d * r) for s, r in rates.items() if hour - 25200 <= s <= hour]
            )
            if end % 3600 >= 2700
            else 0.0
        )
        if sold and t == sold:
            if when and variant == "pair_booked":
                price = D(str(e["trim_px"]))
                known = max(D(0), D(str(total))) + D(str(0.5 * debit))
                realized_half = (
                    d * (price - entry) - cost * (entry + price)
                ) / 2 - known
                if realized_half > 0:
                    lower = up(((d + cost) * entry - realized_half) / (1 - d * cost))
                    booked = float(d * h * lower)
                    if d * (c - booked) <= 0:
                        require(e["reason"] == "crossed_guard")
                    else:
                        require(d * (e["stop"] - booked) >= -1e-9)
            break
        if hi is not None:
            require(d * adverse > float(hi * h))
        needed = (
            (d + cost) * entry + max(D(0), D(str(total))) + D(str(debit)) + slip
        ) / (1 - d * cost)
        floor = up(needed)
        close = d * D(str(c)) / h
        half = ((floor + close) / 2).to_integral_value(rounding=ROUND_CEILING)
        fresh = (end, half, floor) if floor < half <= close - 1 else None
        item = fresh
        if variant == "pair_delay":
            item, wait = wait, fresh
        if item:
            anchor, first, second = item
            if end - anchor > 60 or close < first + 1 or floor > second:
                missed += 1
            elif hi is None or first > hi or second > lo:
                hi = first if hi is None else max(hi, first)
                lo = second if lo is None else max(lo, second)
                logs.append([end, anchor, float(d * hi * h), float(d * lo * h)])
    require(logs == e["slice_log"] and missed == e["discarded"])
    same(e["booked_level"], booked)
    same(e["slice_arm"], logs[0][0] if logs else 0)
    same(e["slice_stop"], logs[-1][2] if logs else 0)
    same(e["pair_base"], logs[-1][3] if logs else 0)
    if lo is not None and variant not in ("pair_booked", "pair_single"):
        require(d * e["stop"] >= float(lo * h) - 1e-9)


def check_panel(src, prior, paths, dest):
    db = read(prior)
    book = json.loads((paths / "paths51.json").read_text())
    flags = {r["key"]: int(r["positive"]) for r in loadcsv(prior / "evidence.csv")}
    require(set(ARMS) == set(book) and db.plans.keys() == flags.keys())
    cases = []
    with StudyTape(src) as tape:
        for v in ARMS:
            require(book[v].keys() == db.events["runner"].keys())
            for k, e in book[v].items():
                p = db.plans[k]
                ref = db.events["runner"][k]
                require(
                    e["key"] == k
                    and e["entry_time"] == ref["entry_time"]
                    and e["exit_end"] <= ref["exit_end"]
                )
                same(ref["entry"], e["entry"])
                if v not in PAIRS:
                    check_path(
                        e, ref, p, tape, "union" if v == "union" else "slice_sync"
                    )
                    continue
                a, f = tape.prices("range", p.symbol)
                h = float(tape.meta[p.symbol]["tickSz"])
                audit_pair(p, e, a, f, h, v)
                old = book["sync"][k]
                for bp in FEES:
                    before = realized(old, bp, False)
                    now = realized(e, bp, False)
                    if now < min(0, before) - 1e-8:
                        cases.append(
                            {
                                "key": k,
                                "variant": v,
                                "fee": bp,
                                "filtered": flags[k],
                                "rank": db.table[k]["rank"],
                                "net_r": now,
                                "sync_r": before,
                                "reason": e["reason"],
                                "partial": e["slice_time"],
                                "arm": e["slice_arm"],
                                "entry": e["entry"],
                                "exit": e["final_px"],
                                "stop": e["stop"],
                                "exit_end": e["exit_end"],
                            }
                        )
    if cases:
        export(dest / "adverse.csv", cases)
    return book
