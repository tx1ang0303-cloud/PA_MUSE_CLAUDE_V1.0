"""Independent cash, execution, leverage cushion and paired outcome review. Offline only."""

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from protect_study import FAMILIES, SAMPLES, TRIALS, source
from verify_minute import require, same


def cushion(entry, initial, units, d, leverage):
    """Illustrative collateral at entry. Not an exchange mark or liquidation model."""
    if (
        type(d) is not int
        or d not in (-1, 1)
        or type(leverage) is not int
        or leverage not in (1, 5, 10, 20, 25)
        or not all(math.isfinite(x) and x > 0 for x in (entry, initial, units))
        or d * (entry - initial) <= 0
    ):
        raise ValueError("bad margin case")
    exit_price = initial - d * 0.02 * entry
    if exit_price <= 0:
        raise ValueError("bad stress price")
    amount = units * entry
    debit = units * (d * (entry - exit_price) + 0.0019 * (entry + exit_price))
    margin = amount / leverage
    return margin, margin - debit - 0.01 * amount


def ledger(x, tape, db):
    k = x["key"]
    f = lambda n: float(x[n])
    t = lambda n: int(x[n])
    entry = f("entry")
    side = t("side")
    q = f("units")
    p = db.plans[k]
    start, end = t("entry_time"), t("exit_end")
    tp, cut = t("first"), t("trim")
    sale = tp or cut
    require(
        not (tp and cut)
        and (not sale or start <= sale < end)
        and p.end <= start < p.expiry
        and end > start
    )
    require(
        (x["symbol"], side) == (p.symbol, p.side) and side * (f("stop") - p.stop) >= 0
    )
    require(t("bar_at") in (0, p.end + 900))
    for flag in ("bar_at", "soft_at", "flat_at", "runner_at"):
        u = t(flag)
        if u:
            require(start < u < end and u % 60 == 0)
            if flag == "runner_at":
                require(tp and u == tp + 60)
            if flag == "soft_at":
                require(x["trial"] == "early")
            if flag == "flat_at" and x["trial"] in (
                "runner",
                "weak_runner",
                "runner_cap",
            ):
                require(sale and u > sale)
    if tp and tp + 60 < end and x["trial"] not in ("base", "bar_only"):
        require(t("runner_at") == tp + 60)
    a, b = tape.prices(db.series[k], x["symbol"])
    i, j = a[:, 0].searchsorted([start, end])
    bars = a[i:j]
    require(
        len(bars) * 60 == end - start
        and bars[0, 0] == start
        and bars[-1, 0] == end - 60
        and bars[-1, 5] > 0
    )
    high, low = bars[-1, 2:4]
    if x["reason"] in ("gap_stop", "crossed_guard", "time"):
        same(f("final_px"), bars[-1, 1])
    elif x["reason"] == "stop":
        same(f("final_px"), f("stop"))
        require(side * ((low if side == 1 else high) - f("stop")) <= 0)
    elif x["reason"] in ("target", "gap_target"):
        require(side * ((high if side == 1 else low) - p.target) >= 0)
    else:
        raise ValueError("unknown exit")
    spec = tape.meta[x["symbol"]]
    same(q, f("qty") * float(spec["ctVal"]))
    lots = f("qty") * 0.5 / float(spec["lotSz"])
    same(lots, round(lots))
    require(f("qty") * 0.5 >= float(spec["minSz"]) - 1e-10)
    same(f("margin"), q * p.entry * 1.001)
    if t("bar_at"):
        j = a[:, 0].searchsorted(p.end)
        u = a[j : j + 15]
        require(
            np.array_equal(u[:, 0], np.arange(p.end, p.end + 900, 60))
            and np.all(u[:, 5] > 0)
        )
        px = np.min(u[:, 3]) if side == 1 else np.max(u[:, 2])
        # Historical quotes can lie between ticks in the frozen contract spec.
        # Round the signed extreme down, then subtract one complete grid step.
        from decimal import ROUND_FLOOR, Decimal

        tick = Decimal(str(spec["tickSz"]))
        steps = (side * Decimal(str(px)) / tick).to_integral_value(rounding=ROUND_FLOOR)
        require(side * f("stop") >= float((steps - 1) * tick) - 1e-9)
        if x["trial"] == "weak_runner":
            require(side * (u[-1, 4] - entry) <= 0)
    fee = t("fee") / 10000
    # Reconstruct the complete cash path with funding charged before same-minute exits.
    rates = {int(stamp): v for stamp, v in b if start < stamp < end}
    held = q
    booked = -q * entry * fee
    peak = 0.0
    for minute, op, _, _, close, _ in bars:
        booked -= side * held * rates.get(int(minute), 0.0) * op
        if minute == sale:
            price = f("half") if tp else f("trim_px")
            held = q / 2
            booked += held * (side * (price - entry) - price * fee)
        price = f("final_px") if minute == end - 60 else close
        net = booked + held * (side * (price - entry) - price * fee)
        peak = max(peak, net)
    same(net, f("net"))
    same(peak, f("peak"))
    return peak


def select(rows, **kw):
    return [x for x in rows if all(x[k] == str(v) for k, v in kw.items())]


def total(rows, key):
    return math.fsum(float(x[key]) for x in rows)


def check(src, out, dest):
    dest.mkdir()
    acc, starts, trades, pairs, paths = [
        loadcsv(out / (k + ".csv"))
        for k in ("accounts", "starts", "trades", "matched", "paths")
    ]
    require(len(acc) == len(SAMPLES) * len(FAMILIES) * (len(TRIALS) + 1) * 3)
    charts = defaultdict(list)
    for x in paths:
        charts[x["sample"], x["family"], x["trial"]].append(float(x["nav"]))
    reviews = []
    margins = []
    for sample in SAMPLES:
        with source(src, sample) as (tape, db, _bounds, begin):
            for x in select(trades, sample=sample):
                ledger(x, tape, db)
            for family in FAMILIES:
                idx = {"sample": sample, "family": family}
                (base,) = select(acc, **idx, trial="base", fee=14)
                old = select(trades, **idx, trial="base", fee=14)
                for name in ("base", *TRIALS):
                    key = dict(**idx, trial=name)
                    rows = select(acc, **key)
                    (main,) = select(rows, fee=14)
                    fills = select(trades, **key, fee=14)
                    nav = np.array(charts[sample, family, name])
                    same(nav[-1] - 500, float(main["net"]))
                    same(max(np.maximum.accumulate(nav) - nav), main["dd_cash"])
                    for x in rows:
                        t = select(trades, **key, fee=x["fee"])
                        s = select(starts, **key, fee=x["fee"])
                        same(len(s), len(begin))
                        same(sum(float(y["net"]) > 0 for y in s), x["positive_starts"])
                        same(len(t), x["n"])
                        same(total(t, "net"), x["net"])
                        same(
                            sum(
                                float(y["net"]) < 0 and float(y["peak"]) > 1e-8
                                for y in t
                            ),
                            x["positive_to_loss"],
                        )
                        require(
                            all(
                                int(y["slots"]) <= 5
                                and float(y["max_total"]) <= 0.01250001
                                and float(y["max_single"]) <= 0.00250001
                                for y in s
                            )
                        )
                    if name == "base":
                        for lev in (1, 5, 10, 20, 25):
                            z = [
                                cushion(
                                    float(y["entry"]),
                                    float(y["initial_stop"]),
                                    float(y["units"]),
                                    int(y["side"]),
                                    lev,
                                )
                                for y in fills
                            ]
                            margins.append(
                                dict(
                                    **idx,
                                    lever=lev,
                                    fills=len(z),
                                    mean_margin=math.fsum(a for a, _ in z) / len(z)
                                    if z
                                    else None,
                                    worst_cushion=min((b for _, b in z), default=None),
                                    below=sum(b < 0 for _, b in z),
                                )
                            )
                        continue
                    fixed = select(pairs, **key)
                    require(
                        len(old) == len(fixed)
                        and {x["key"] for x in fixed} == {x["key"] for x in old}
                    )
                    same(total(fixed, "original"), base["net"])
                    same(
                        total(fixed, "delta"), total(fixed, "net") - float(base["net"])
                    )
                    worse = sum(
                        float(y["net"]) < min(float(y["original"]), 0) - 1e-8
                        for y in fixed
                    )
                    same(worse, total(fixed, "lost_more"))

                    def val(k, r=main):
                        return float(r[k])

                    def orig(k, r=base):
                        return float(r[k])

                    gates = {
                        "positive": all(float(z["net"]) > 0 for z in rows),
                        "stable": val("positive_starts") == len(begin),
                        "positive_interval": val("lower") > 0,
                        "paired": val("paired_lower") > 0,
                        "robust": min(val("stock_less_best"), val("crypto_less_best"))
                        > 0,
                        "floors": all(int(z["floor_breaks"]) == 0 for z in rows),
                        "first": all(int(z["first_loss"]) == 0 for z in rows),
                        "cash": val("back") <= 1e-8,
                        "no_green_loss": val("positive_to_loss") == 0,
                        "improved": val("net") > orig("net"),
                        "loss": val("debit") >= orig("debit") - 1e-8,
                        "worst": val("worst") >= orig("worst") - 1e-8,
                        "drawdown": val("dd") <= orig("dd") + 1e-10,
                        "streak": val("streak") <= orig("streak"),
                        "matched_loss": worse == 0,
                        "no_expansion": not any(
                            int(e["expanded"]) for e in select(starts, **key)
                        ),
                        "slip": val("extra_stop") > 0,
                    }
                    reviews.append(
                        dict(
                            **key,
                            original=orig("net"),
                            net=val("net"),
                            matched=total(fixed, "net"),
                            matched_green_loss=total(fixed, "green_loss"),
                            worse=worse,
                            winners_delta=total(
                                [y for y in fixed if float(y["original"]) > 0], "delta"
                            ),
                            losers_delta=total(
                                [y for y in fixed if float(y["original"]) < 0], "delta"
                            ),
                            reallocation=val("net") - total(fixed, "net"),
                            lost_second=sum(
                                y["old_second"] == "1" and y["new_second"] == "0"
                                for y in fixed
                            ),
                            blocked_by=" ".join(n for n, b in gates.items() if not b),
                            financial_pass=all(gates.values()),
                        )
                    )
            print(sample, "cash verified", flush=True)
    export(dest / "gates.csv", reviews)
    export(dest / "cushion.csv", margins)
    print(
        "Repriced",
        len(trades),
        "summaries",
        len(acc),
        "passed financial checks",
        sum(x["financial_pass"] for x in reviews),
        "of",
        len(reviews),
    )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
