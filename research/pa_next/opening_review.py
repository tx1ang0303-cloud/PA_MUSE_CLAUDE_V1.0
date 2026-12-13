"""Independent admission, path economics and financial review of opening-range trials."""

import sys
from collections import Counter, defaultdict
from decimal import ROUND_FLOOR
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from statistics import median

import numpy as np

from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import read
from opening_range import MARKETS, START, calendar
from opening_study import MONTHS, POOLS, TESTS
from protect_review import ledger, select, total
from protect_study import FEES
from recent_inputs import END, SHIFT
from verify_minute import require, same


def dec(x):
    return D(str(x))


def buckets(src, root, meta):
    with np.load(src / "sessions.npz") as z:
        bars = {s: z[s] for s in z}
    dates = list(calendar())
    clocks = np.concatenate([np.arange(a, b, 900) for a, b in dates])
    hist = defaultdict(list)
    for s, series in bars.items():
        require(np.array_equal(clocks[clocks >= series[0, 0]], series[:, 0]))
        starts = series[:, 0].searchsorted([a for a, b in dates])
        cuts = series[:, 0].searchsorted([b for a, b in dates])
        for (a, b), i, j in zip(dates, starts, cuts, strict=True):
            day = series[i:j]
            if (
                (j - i) * 900 == b - a
                and max(day[:, 5]) > 0
                and max(day[:, 2]) > min(day[:, 3])
            ):
                hist[s].append(
                    (fsum(day[:, 5]), (max(day[:, 2]) - min(day[:, 3])) / day[0, 1])
                )
            else:
                hist[s].append(None)
    recorded = loadcsv(root / "rank.csv")
    ranked = {(int(r["session"]), r["symbol"]): r for r in recorded}
    require(len(ranked) == len(recorded))
    checked = 0
    for i, (a, b) in enumerate(dates):
        if a < START:
            continue
        for market in MARKETS:
            pool = []
            for s in bars:
                w = hist[s][i - 10 : i]
                if meta[s]["market"] != market or len(w) < 10 or None in w:
                    continue
                pool.append((-fsum(p[0] for p in w), s, median(p[1] for p in w)))
            for rank, (v, s, width) in enumerate(sorted(pool)[:24], 1):
                x = ranked[a, s]
                same(x["rank"], rank)
                same(x["normal"], width)
                same(x["prior"], -v)
                checked += 1
    require(checked == len(recorded))
    return bars, ranked, dict(dates)


def verify_signal(r, raw, tick, close):
    """Signed coordinates. Check which excursion was first and which resolution was first."""
    d = int(r["side"])
    a = int(r["origin"])
    sign = d * a
    tick = dec(tick)
    t = int(r["session"])
    end = int(r["end"])
    z = raw[slice(*raw[:, 0].searchsorted([t, end]))]
    require(
        5 <= len(z) <= 16
        and len(z) * 900 == end - t
        and min(z[:, 5]) > 0
        and end <= close - 4500
    )
    u, v = dec(max(z[:4, 2])), dec(min(z[:4, 3]))
    same(u, r["high"])
    same(v, r["low"])
    edge = u if a == 1 else v
    same(edge, r["edge"])
    start = 0
    prev = broken = strong = False
    for j in range(4, len(z)):
        stamp, o, h, l, c, _ = z[j]
        top = dec(h) - u >= tick
        bottom = v - dec(l) >= tick
        require(not (top and bottom))
        if not start:
            if not (top or bottom):
                continue
            require(top == (a == 1))
            start = stamp + 900
        y = a * dec(c)
        low, high = sorted((a * dec(h), a * dec(l)))
        out = y > a * edge
        bold = y > a * dec(o) and y >= (high + low) / 2
        hold = out and broken and low <= a * edge and bold
        fade = y < a * edge and y < a * dec(o) and y <= (high + low) / 2
        if hold or fade:
            require(j == len(z) - 1 and hold == (sign == 1))
            break
        if prev and out and bold and a * (c - z[j - 1, 4]) > 0:
            strong = True
        prev = bold and out
        broken = broken or out
    else:
        raise ValueError("no resolution")
    same(start, r["extreme_end"])
    require(int(r["strong"]) == int(strong))
    require((sign == 1) == (r["family"] == "continuation"))

    def floor(y):
        return (y / tick).to_integral_value(rounding=ROUND_FLOOR) * tick

    enter = -floor(-max(d * dec(h), d * dec(l))) + tick
    stop = floor(min(d * dec(l), d * dec(h))) - tick
    same(d * enter, r["entry"])
    same(d * stop, r["stop"])
    p1 = floor(d * edge + (u - v) / 2)
    p2 = floor(d * edge + u - v)
    same(d * p1, r["partial"])
    same(d * p2, r["target"])
    x = enter * (1 + d * D(".0005"))
    adverse = stop - D(".001") * d * enter
    risk = enter - adverse + D(".0014") * d * (enter + adverse)
    net = [p - x - D(".0019") * d * (p + x) for p in (p1, p2)]
    require(2 * net[0] >= risk and net[1] >= risk)
    if r["market"] == "stock":
        same(r["exit_by"], close - 900)
    else:
        require(not r["exit_by"] and end + 259260 <= END)


def independent_cost(x, fee):
    f = lambda n: float(x[n])
    d = f("side")
    q = f("units")
    out = f("final_px")
    if int(x["first"]):
        out = (out + f("half")) / 2
    if int(x["trim"]):
        out = (out + f("trim_px")) / 2
    gross = d * q * (out - f("entry"))
    paid = fee * q * (out + f("entry")) / 10000
    return gross, paid


def verify_all(src, root, db, tape):
    bars, ranked, cal = buckets(src, root, tape.meta)
    signals = loadcsv(root / "signals.csv")
    seen = set()
    result = []
    for r in signals:
        k, s = r["key"], r["symbol"]
        stamp = int(r["session"])
        x = ranked[stamp, s]
        require(
            x["status"] == "eligible"
            and x["rank"] == r["rank"]
            and (stamp, s) not in seen
        )
        seen.add((stamp, s))
        same(x["normal"], r["normal"])
        same(int(float(r["relative"]) <= float(r["normal"]) / 2), r["small"])
        verify_signal(r, bars[s], tape.meta[s]["tickSz"], cal[stamp])
        a, f = tape.prices("range", s)
        t = int(r["end"])
        i, j = a[:, 0].searchsorted([t - 900, t + 900])
        m = a[i:j]
        require(np.array_equal(m[:, 0], np.arange(t - 900, t + 900, 60)))
        last = bars[s][bars[s][:, 0].searchsorted(t - 900)]
        live = m[:15][m[:15, 5] > 0]
        actual = [live[0, 1], max(live[:, 2]), min(live[:, 3]), live[-1, 4]]
        require(np.isclose(last[5], fsum(live[:, 5]), rtol=1e-5, atol=1e-5))
        if not np.allclose(last[1:5], actual, rtol=1e-10, atol=1e-12):
            raise ValueError(("minute mismatch", s, t, last, actual))
        cap = (
            min(median(m[:15, 5]), sorted(m[:15, 5])[1]) * 0.1 if m[14, 5] > 0 else 0.0
        )
        require((cap >= 90) == (k in db.plans))
        if k not in db.plans:
            continue
        same(db.caps[k], cap)
        p = db.plans[k]
        hit = 0
        for ts, _, h, l, _, v in m[15:]:
            if not v:
                continue
            if h >= p.entry if p.side == 1 else l <= p.entry:
                hit = int(ts)
                break
            if l <= p.stop if p.side == 1 else h >= p.stop:
                break
        require(db.pending[k].hit == hit)
        accepted = bool(hit)
        if hit:
            d = p.side
            tick = D(str(tape.meta[s]["tickSz"]))
            steps = D(str(p.entry * (d + 0.0005))) / tick
            bound = steps.to_integral_value(rounding=ROUND_FLOOR) * tick
            accepted = d * D(str(m[m[:, 0] == hit][0, 1])) <= bound
            require(db.pending[k].release == hit + 60)
        require(accepted == (k in db.events["runner"]) == (k in db.events["base"]))
        if not accepted:
            continue
        e = db.events["runner"][k]
        same(hit, e["entry_time"])
        vals = independent_cost({**e, "units": 1}, 14)
        end = e["exit_end"]
        ii, jj = a[:, 0].searchsorted([hit, end])
        require(len(a[ii:jj]) * 60 == end - hit and a[jj - 1, 5] > 0)
        b, c = f[:, 0].searchsorted([hit + 1, end])
        sale = e["first"] or e["trim"]
        debit = fsum(
            p.side
            * rate
            * a[a[:, 0].searchsorted(time), 1]
            * (0.5 if sale and time > sale else 1.0)
            for time, rate in f[b:c]
        )
        for value, name in zip(
            (vals[0], vals[1] / 2, debit), ("gross_r", "cost_r", "carry_r"), strict=True
        ):
            same(value / e["unit"], e[name])
        result.append(
            {
                "key": k,
                "market": p.market,
                "rank": int(r["rank"]),
                "family": r["family"],
                "symbol": s,
                "time": hit,
                "gross": e["gross_r"],
                "fees": e["cost_r"] * 2,
                "carry": e["carry_r"],
                "net": e["net_r"] - e["cost_r"],
                "first": int(bool(e["first"])),
                "trim": int(bool(e["trim"])),
            }
        )
    require(len(seen) == sum(x["status"] == "eligible" for x in ranked.values()))
    print(
        "verified",
        len(ranked),
        "rankings",
        len(seen),
        "setups",
        len(db.plans),
        "liquid",
        len(result),
        "triggered",
        flush=True,
    )
    return result


def keep(p, r, label):
    trend = r["family"] == "continuation"
    label = label.removesuffix("_free")
    if label == "cost":
        s = p.side
        risk = (
            s * (p.entry - p.stop)
            + 0.001 * p.entry
            + 0.0014 * (p.entry + p.stop - s * 0.001 * p.entry)
        )

        def after(px):
            paid = p.entry * (1 + 0.0005 * s)
            return s * (px - paid) - 0.0019 * (px + paid)

        return (
            min(
                after(p.partial) - risk,
                after(p.target) - 2 * risk,
                risk - 0.014 * (p.entry + p.partial),
            )
            >= -1e-12
        )
    size = float(r["relative"]) * 2 <= float(r["normal"])
    double = bool(int(r["strong"]))
    if label == "union":
        return True
    if label == "agreement":
        return size == double == trend
    if label == "width":
        return size == trend
    if label == "follow":
        return double == trend
    return r["family"] == label


def economics(tx, db, fee, *, paths=None):
    g, paid = independent_cost(tx, fee)
    events = db.events["runner"] if paths is None else paths
    carry = float(tx["risk"]) * events[tx["key"]]["carry_r"]
    same(g - paid - carry, tx["net"])
    return g, paid, carry


def review(
    src,
    root,
    dest,
    *,
    variants=TESTS,
    admit=keep,
    strict=False,
    origins=MONTHS,
    exit_book=None,
):
    require(variants[0] == "union" and len(variants) == len(set(variants)))
    require(origins and origins == MONTHS[-len(origins) :])
    dest.mkdir()
    db = read(root)
    monthly, market, gates, paths = [], [], [], []
    counts = Counter()
    with StudyTape(src) as tape:
        opportunities = verify_all(src, root, db, tape)
        export(dest / "opportunity.csv", opportunities)
        for sample in POOLS:
            groups = defaultdict(list)
            starts = defaultdict(list)
            periods = defaultdict(list)
            for fee in FEES:
                folder = root / (sample + "_" + str(fee))

                def read_csv(n, p=folder):
                    return loadcsv(p / (n + ".csv"))

                accounts, trades, restarts, orders = [
                    read_csv(n) for n in ("accounts", "trades", "starts", "orders")
                ]
                counts.update(
                    accounts=len(accounts),
                    trades=len(trades),
                    starts=len(restarts),
                    orders=len(orders),
                )
                require(len(accounts) == len(variants))
                base = {x["key"]: x for x in select(trades, variant="union")}
                reserved = {x["key"]: x for x in select(orders, variant="union")}
                if fee == 14:
                    plans = read_csv("plans")
                    counts.update(plans=len(plans))
                    if sample != "recent":
                        horizon = read_csv("periods")
                        counts.update(periods=len(horizon))
                for label in variants:
                    tag = {"sample": sample, "variant": label}
                    events = (
                        exit_book[label]
                        if exit_book is not None
                        else db.events["runner"]
                    )
                    require(events.keys() == db.events["runner"].keys())
                    (row,) = select(accounts, variant=label)
                    groups[label].append(row)
                    tx = select(trades, variant=label)
                    intents = select(orders, variant=label)
                    hist = select(restarts, variant=label)
                    starts[label].extend(hist)
                    require(len(hist) == (1 if sample == "recent" else len(origins)))
                    for r in hist:
                        require(
                            int(r["slots"]) <= 5
                            and float(r["max_single"]) <= 0.00250001
                            and float(r["max_total"]) <= 0.01250001
                            and int(r["breaches"]) == 0
                        )
                    allowed = {
                        k
                        for k, p in db.plans.items()
                        if (int(db.table[k]["rank"]) > 12) == (sample == "reserve")
                        and (sample != "recent" or p.end >= SHIFT)
                        and admit(p, db.table[k], label)
                    }
                    same(len(allowed), row["signals"])
                    same(
                        fsum(float(x["net"]) for k, x in base.items() if k in allowed),
                        row["fixed"],
                    )
                    same(sum(k in allowed for k in base), row["retained"])
                    modern = {x["key"]: x for x in tx}
                    require(
                        len(modern) == len(tx) == int(row["n"])
                        and modern.keys() <= allowed
                    )
                    same(len(intents), row["orders"])
                    same(total(tx, "net"), row["net"])
                    same(total(tx, "net") - total(base.values(), "net"), row["delta"])
                    worse = sum(
                        float(x["net"])
                        < min(0.0, float(base[k]["net"]) if k in base else 0.0) - 1e-8
                        for k, x in modern.items()
                    )
                    same(worse, row["worse"])
                    proposed = {x["key"]: x for x in intents}
                    require(
                        len(intents) == len(proposed)
                        and modern.keys() <= proposed.keys() <= allowed
                    )
                    if not label.endswith("_free"):
                        require(
                            modern.keys() <= base.keys()
                            and proposed.keys() <= reserved.keys()
                        )
                        for k, x in proposed.items():
                            old = reserved[k]
                            require(
                                x["signal"] == old["signal"]
                                and float(x["qty"]) <= float(old["qty"])
                                and float(x["amount"]) <= float(old["amount"])
                            )
                            if k in modern:
                                same(modern[k]["entry_time"], base[k]["entry_time"])
                    for x in tx:
                        ledger(x, tape, db)
                        economics(x, db, fee, paths=events)
                    if fee != 14:
                        continue
                    trace = select(plans, variant=label)
                    require(
                        len(trace) == len(allowed)
                        and {x["key"] for x in trace} == allowed
                    )
                    for data in trace:
                        k = data["key"]
                        same(data["filled"], k in modern)
                        same(data["reserved"], k in proposed)
                        same(data["hit"], k in db.events["runner"])
                    for m in MARKETS:
                        mtr = select(tx, market=m)
                        for family in ("all", "continuation", "rejection"):
                            fills = [
                                x
                                for x in mtr
                                if family == "all"
                                or db.table[x["key"]]["family"] == family
                            ]
                            z = [
                                x
                                for x in trace
                                if x["market"] == m
                                and (family == "all" or x["family"] == family)
                            ]
                            gross, fees, carry = (
                                map(
                                    fsum,
                                    zip(
                                        *(
                                            economics(x, db, fee, paths=events)
                                            for x in fills
                                        ),
                                        strict=True,
                                    ),
                                )
                                if fills
                                else (0.0, 0.0, 0.0)
                            )
                            same(total(z, "filled"), len(fills))
                            market.append(
                                dict(
                                    **tag,
                                    market=m,
                                    family=family,
                                    candidates=len(z),
                                    hit=int(total(z, "hit")),
                                    reserved=int(total(z, "reserved")),
                                    n=len(fills),
                                    wins=sum(float(x["net"]) > 0 for x in fills),
                                    gross=gross,
                                    fees=fees,
                                    carry=carry,
                                    net=total(fills, "net"),
                                )
                            )
                    if sample != "recent":
                        for n in (1, 3):
                            z = select(horizon, variant=label, months=n)
                            require(
                                len(z)
                                == len({r["start"] for r in z})
                                == len(origins) - n
                            )
                            changes = [float(r["pct"]) for r in z]
                            for x in z:
                                same(float(x["pct"]) * 5, x["net"])
                            item = dict(
                                **tag,
                                months=n,
                                count=len(z),
                                positive=sum(v > 1e-9 for v in changes),
                                negative=sum(v < -1e-9 for v in changes),
                                idle=sum(int(x["n"]) == 0 for x in z),
                                mean=fsum(changes) / len(z),
                                median=median(changes),
                                best=max(changes),
                                worst=min(changes),
                                goal=sum(v >= 20 for v in changes),
                            )
                            monthly.append(item)
                            periods[label].append(item)
                    paths.append(
                        dict(
                            **tag,
                            net=row["net"],
                            fixed=row["fixed"],
                            delta=row["delta"],
                            lost=int(len(base) - int(row["retained"])),
                            new=row["new"],
                            lot_impact=float(row["net"]) - float(row["fixed"]),
                            worst=row["worst"],
                            debit=row["debit"],
                            slots=row["slots"],
                            first=row["first"],
                            first_loss=row["first_loss"],
                            positive_to_loss=row["positive_to_loss"],
                            back=row["back"],
                            drawdown=row["dd_cash"],
                        )
                    )
            ref = select(groups["union"], fee=14)[0]
            for label in variants[1:]:
                rows = groups[label]
                r = select(rows, fee=14)[0]

                def val(k, u=r):
                    return float(u[k])

                def prior(k, u=ref):
                    return float(u[k])

                hist = starts[label]
                tests = {
                    "profitable": all(val("net", a) > 0 for a in rows),
                    "starts": val("positive_starts") == val("starts"),
                    "confidence": val("lower") > 0,
                    "paired": val("paired_lower") > 0,
                    "markets": min(val("crypto_less_best"), val("stock_less_best")) > 0,
                    "first": all(val("first_loss", a) == 0 for a in rows),
                    "floor": all(val("floor_breaks", a) == 0 for a in rows),
                    "cash": val("back") <= 1e-8,
                    "green": val("positive_to_loss") == 0,
                    "improves": val("net") > prior("net"),
                    "loss": val("debit") >= prior("debit") - 1e-8,
                    "worst": val("worst") >= prior("worst") - 1e-8,
                    "drawdown": val("dd") <= prior("dd") + 1e-10,
                    "streak": val("streak") <= prior("streak"),
                    "no_expansion": not any(int(x["worse"]) for x in hist),
                    "slip": val("extra_stop") > 0,
                    "periods": all(x["positive"] == x["count"] for x in periods[label]),
                }
                if strict:
                    tests.update(
                        all_starts=all(float(x["net"]) > 0 for x in hist),
                        all_first=all(int(x["first_loss"]) == 0 for x in hist),
                        no_giveback=val("giveback") <= 1e-8,
                    )
                gates.append(
                    {
                        "sample": sample,
                        "variant": label,
                        "net": val("net"),
                        "restarts": len(hist),
                        "worse": sum(int(x["worse"]) > 0 for x in hist),
                        "passed": all(tests.values()),
                        "failed": " ".join(k for k, v in tests.items() if not v),
                    }
                )
            print(sample, "matched", flush=True)
    for name, rows in (
        ("periods", monthly),
        ("markets", market),
        ("gates", gates),
        ("controls", paths),
    ):
        export(dest / (name + ".csv"), rows)
    print(dict(counts), sum(x["passed"] for x in gates), "passed of", len(gates))


if __name__ == "__main__":
    review(*map(Path, sys.argv[1:]))
