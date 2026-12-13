"""Independent evidence for the first eligible loss trim, including omissions."""

import hashlib
from math import fsum
from pathlib import Path

from compare import export, loadcsv
from path_effects import effects
from verify_minute import require, same


def inspect(p, e, base, prices, rates, minutes, tick):
    d = p.side
    start = e["wait_start"]
    finish = e["wait_end"]
    require(
        e["entry_time"] == base["entry_time"]
        and e["entry"] == base["entry"]
        and e["unit"] == base["unit"]
    )
    if not start:
        require(not finish and e["wait_reason"] in ("none", "immediate"))
        for key in (
            "exit_end",
            "final_px",
            "first",
            "trim",
            "trim_px",
            "stop",
            "stress_r",
        ):
            require(e[key] == base[key])
        return {}
    require(
        start == base["trim"] and start % 900 == 0 and e["wait_px"] == base["trim_px"]
    )
    require(start >= e["entry_time"] + 900 and start < finish <= e["exit_end"])
    require(
        d * (e["wait_stop"] - e["wait_old"]) > 0
        and d * (e["wait_old"] - p.stop) >= 0
        and d * (e["stop"] - e["wait_stop"]) >= 0
    )
    extra = d * (e["wait_stop"] - (e["wait_px"] + e["wait_old"]) / 2)
    require(
        extra + 1e-10 >= 0.0005 * e["entry"]
        and extra <= 0.0005 * e["entry"] + tick + 1e-10
    )
    if e["wait_reason"] in ("timeout", "broken"):
        require(e["trim"] == finish and e["trim"] < e["exit_end"])
    if e["wait_reason"] == "timeout":
        require(finish >= start + minutes * 60)
    i, j = prices[:, 0].searchsorted(
        [
            e["entry_time"],
            min(p.end + 259200, p.exit_by or p.end + 259200, start + 14400),
        ]
    )
    block = prices[i:j]
    grid = {int(t): r for t, r in rates if e["entry_time"] < t < start + 14400}
    best = {}
    cross = {}
    carry = 0.0
    old = e["wait_old"]
    new = e["wait_stop"]
    limit = start + 60 * minutes
    active = True
    for stamp, o, h, l, c, v in block:
        t = int(stamp)
        carry += grid.get(t, 0) * o * d
        if t < start or not v:
            continue
        if t == start:
            same(o, e["wait_px"])

        def mark(px):
            return (d * (px - e["entry"]) - 0.0014 * (px + e["entry"]) - carry) / e[
                "unit"
            ]

        if t == start:
            best["initial"] = mark(o)
        if t < finish and active:
            require(t < limit or e["wait_reason"] == "exit")
            if t > start and mark(o) >= 0:
                require(e["wait_reason"] == "exit" and t + 60 == finish)
            if d * ((l if d == 1 else h) - new) <= 0:
                require(e["wait_reason"] == "exit" and t + 60 == finish)
                active = False
            elif t + 60 < finish:
                require(mark(c) < 0)
        for label, barrier in [("current", old), ("tight", new)]:
            if label in cross:
                continue
            if d * (o - barrier) <= 0:
                cross[label] = ("stop", t)
            elif mark(o) >= 0:
                cross[label] = ("green", t)
            elif d * ((l if d == 1 else h) - barrier) <= 0:
                cross[label] = ("stop", t + 60)
            elif mark(c) >= 0:
                cross[label] = ("green", t + 60)
            if (
                t + 60 <= limit
                and label == "tight"
                and (label not in cross or cross[label][0] == "green")
            ):
                best["peak"] = max(best.get("peak", best["initial"]), mark(c))
        if len(cross) == 2 and t + 60 >= finish:
            break
    info = dict(initial=best["initial"], peak=best.get("peak", best["initial"]))
    for label in ("current", "tight"):
        state, at = cross.get(
            label,
            (
                "capped"
                if len(block) and block[-1, 0] + 60 < start + 14400
                else "unresolved",
                0,
            ),
        )
        info[label] = state
        info[label + "_time"] = at
    return info


def audit(tape, db, root, out, periods):
    h = hashlib.sha256(
        Path(__file__)
        .with_name("rebound_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    ).hexdigest()
    require(h == "f9879e5469fbc05206990a44a35d36ea45f94fb8baf024bd00bdc1c2590b925c")
    base = db.events["plain"]
    rows = []
    cash = []
    for m in ["wait15", "wait30", "bounce"]:
        for k, e in db.events[m].items():
            p = db.plans[k]
            n = db.series[k]
            x = base[k]
            info = inspect(
                p,
                e,
                x,
                *tape.prices(n, p.symbol),
                15 if m == "bounce" else int(m[4:]),
                float(tape.meta[p.symbol]["tickSz"]),
            )
            if not info:
                continue
            require(
                db.events["wait15"][k]["wait_start"]
                == db.events["wait30"][k]["wait_start"]
                == db.events["bounce"][k]["wait_start"]
            )
            a, f = tape.prices(n, p.symbol)
            if e["wait_reason"] == "bounce":
                require(
                    m == "bounce" and e["wait_end"] == e["trim"] < e["wait_start"] + 900
                )
                closes = a[
                    (a[:, 0] >= e["wait_start"])
                    & (a[:, 0] < e["trim"])
                    & (a[:, 5] > 0),
                    4,
                ]
                require(
                    p.side * (closes[-1] - e["wait_px"]) >= e["wait_px"] * 0.0019
                    and all(
                        p.side * (c - e["wait_px"]) < e["wait_px"] * 0.0019
                        for c in closes[:-1]
                    )
                )
            from chain_cash import postings

            shadow = dict(e, first=0, trim=e["wait_start"], trim_px=e["wait_px"], qty=1)
            fixed = fsum(v for _, _, v in postings(shadow, a, f, 1, 14)) / e["unit"]
            rows.append(
                dict(
                    mode=m,
                    sample=n,
                    key=k,
                    market=p.market,
                    family=db.table[k]["family"],
                    start=e["wait_start"],
                    end=e["wait_end"],
                    reason=e["wait_reason"],
                    entry=e["entry"],
                    mark=e["wait_px"],
                    old=e["wait_old"],
                    new=e["wait_stop"],
                    before=x["stress_r"],
                    after=e["stress_r"],
                    delay=e["stress_r"] - fixed,
                    residual=fixed - x["stress_r"],
                    delta=e["stress_r"] - x["stress_r"],
                    **info,
                )
            )
        for n in periods:

            def ledger(label):
                return {
                    r["key"]: r for r in loadcsv(root / n / f"{label}_14_trades.csv")
                }

            a, b = ledger("aligned"), ledger(m)
            changes = list(effects(base, db.events[m], a, b))
            same(
                fsum(z["change"] for z in changes),
                fsum(float(x["net"]) for x in b.values())
                - fsum(float(x["net"]) for x in a.values()),
            )
            cash.extend(dict(sample=n, mode=m, **z) for z in changes)
    export(out / "rebound.csv", rows)
    export(out / "rebound_cash.csv", cash)
