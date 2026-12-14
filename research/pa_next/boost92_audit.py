"""Audit proposal chronology and incremental cash from market files and CSV only."""

import json
import sys
from decimal import Decimal
from math import ceil, floor
from pathlib import Path
from types import SimpleNamespace

from boost92_data import load as annual
from boost92_size import check
from compare import export, loadcsv
from trend91_data import load as old
from triangle88_minute import load as minutes
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def examine(z, info, data):
    bars, rates = data
    t, begin, end, part, d, be, finish = map(
        int,
        [z[k] for k in ("add_signal", "start", "end", "part", "side", "be", "add_end")],
    )
    q, e, stop, line, tail, entry, lots, u = map(
        float,
        [
            z[k]
            for k in (
                "u",
                "fill",
                "stop",
                "add_line",
                "add_runner",
                "add_entry",
                "add_lots",
                "add_units",
            )
        ],
    )
    tick = float(info["tickSz"])
    step = 60 if "minute" in z["mode"] else 900
    require(
        t % 900 == 0
        and begin < t - 900
        and 0 < be <= t < (part or end)
        and d * (line - tail) > 0
    )
    prior = [r for r in json.loads(z["stops"]) if r[0] <= t]
    close(prior[-1][1], line)
    require(d * (tail - prior[-1][2]) >= -1e-10)

    def bar(at):
        first, last = bars[:, 0].searchsorted([at - 900, at])
        b = bars[first:last]
        if len(b) * step != 900 or b[:, 5].min() <= 0:
            return None
        require(b[0, 0] == at - 900 and b[-1, 0] == at - step)
        return (
            d * b[0, 1],
            max(d * b[:, 2 if d > 0 else 3]),
            min(d * b[:, 3 if d > 0 else 2]),
            d * b[-1, 4],
        )

    o, h, l, c = bar(t)
    close(d * c, float(z["add_quote"]))
    r = d * (e - stop)
    require(c > o and 2 * c >= h + l and c - d * e >= r and c > d * line)
    if z["arm"] == "resume":
        require(c > bar(t - 900)[1])
        prior = False
        for j in range(t - 900, max(begin + 900, be - 1), -900):
            a, b = bar(j), bar(j - 900)
            if a is None or b is None:
                break
            if a[2] < b[2] or a[3] < b[3]:
                prior = True
                break
        require(prior)
    else:
        require(z["arm"] in ("press", "lite"))
    if not u:
        require(z["add_status"] != "filled" and not float(z["add_net"]))
        return
    require(z["add_status"] == "filled" and t < finish == (part or end))
    close(float(z["partial"] if part else z["exit"]), float(z["add_exit"]))
    i = bars[:, 0].searchsorted(t)
    require(bars[i, 0] == t and bars[i, 5] > 0)
    px = bars[i, 1]
    require(
        d * px <= c + 0.0005 * abs(c) + 1e-10
        and d * (px - e) >= r
        and d * (px - line) > 0
    )

    def snap(v):
        n = v / tick
        return (ceil(n - 1e-7) if d == 1 else floor(n + 1e-7)) * tick

    close(snap(px * (1 + 0.0005 * d)), entry)
    close(snap(d * c * (1 + 0.0005 * d) ** 2), float(z["add_limit"]))
    require(d * (entry - snap(e + 2 * d * r)) < 1e-10)
    require(
        Decimal(z["add_lots"]) % Decimal(info["lotSz"]) == 0
        and Decimal(z["add_lots"]) >= Decimal(info["minSz"])
    )
    close(lots * float(info["ctVal"]), u)
    require(
        lots <= float(z["add_proposed"])
        and u <= q + 1e-10
        and entry * u <= float(z["nominal"]) + 1e-8
    )
    basis = float(z["add_basis"])
    require(
        0 < basis <= 500
        and float(z["add_reserved"]) <= 0.90 * basis + 1e-8
        and float(z["add_risk_sum"]) <= 0.0125 * basis + 1e-8
    )

    def funding(left, right, size):
        first, last = rates[:, 0].searchsorted([left + 1, right])
        val = 0.0
        for dt, rate in rates[first:last]:
            j = bars[:, 0].searchsorted(dt) - 1
            while j >= 0 and bars[j, 5] <= 0:
                j -= 1
            require(j >= 0 and bars[j, 0] >= left)
            val += d * size * bars[j, 4] * rate
        return val

    paid = funding(begin, t + 1, q)
    close(paid, float(z["add_paid"]))

    def stressed(fill, price, units):
        out = (price - d * 0.02 * fill) * (1 - 0.0005 * d)
        return units * (d * (out - fill) - 0.0019 * (out + fill) - 0.001 * fill)

    bank = stressed(e, line, q / 2) + stressed(e, tail, q / 2) - paid
    risk = -stressed(entry, line, u)
    close(bank, float(z["add_before"]))
    close(risk, float(z["add_shock"]))
    share = 0.25 if z["arm"] == "lite" else 0.5
    require(0 < risk <= min(bank * share, float(z["risk"])) + 1e-8)
    x = float(z["add_exit"])
    fee = 0.0019 if "stress" in z["mode"] else 0.0014
    cost = fee * u * (entry + x)
    carry = funding(t, finish, u)
    gross = d * (x - entry) * u
    for k, v in (
        ("fees", cost),
        ("gross", gross),
        ("carry", carry),
        ("net", gross - cost - carry),
    ):
        close(v, float(z["add_" + k]))
        key = "funding" if k == "carry" else k
        close(v + float(z["core_" + key]), float(z[key]))


def main(parent, folder, books, dest):
    check()
    dest.mkdir()
    rows = [r for r in loadcsv(books / "trades.csv") if int(r["add_signal"])]
    raw, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    names = sorted({z["s"] for z in rows if "minute" in z["mode"]})
    other = (
        minutes(
            parent, folder / "snapshot", raw, [SimpleNamespace(s=s, t=0) for s in names]
        )
        if names
        else {}
    )
    feeds = {"annual": annual(folder / "year22"), "transfer": old(folder / "external")}
    earlier = {w: d for w, _, d, *_ in pairs(parent)}
    for z in rows:
        p, w, s = z["pool"], z["window"], z["s"]
        source = (
            earlier[w]
            if p == "paired"
            else other
            if "minute" in z["mode"]
            else feeds.get(p, raw)
        )
        examine(z, specs[s], source[s])
    export(
        dest / "verified.csv",
        [
            {
                k: z[k]
                for k in (
                    "pool",
                    "window",
                    "mode",
                    "arm",
                    "s",
                    "start",
                    "add_signal",
                    "add_status",
                    "add_units",
                    "add_before",
                    "add_shock",
                    "add_net",
                    "net",
                )
            }
            for z in rows
        ],
    )
    print(
        "requests", len(rows), "fills", sum(z["add_status"] == "filled" for z in rows)
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
