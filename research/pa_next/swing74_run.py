"""Replay independent order books and decompose PnL by original idea."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from compare import export
from follow73_run import metrics
from follow73_trade import Timer
from swing74_data import sets
from swing74_entry import ARMS, Position
from verify_minute import require
from wave71_book import run

EPS = 1e-8


def indexed(trades):
    index = {(z["s"], z["origin"], z["side"]): z for z in trades}
    require(len(index) == len(trades))
    return index


def delta(old, new):
    a, b = indexed(old), indexed(new)
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        u, v = (x["net"] if x else 0), (y["net"] if y else 0)
        both = bool(x and y)
        yield {
            "s": key[0],
            "origin": key[1],
            "side": key[2],
            "group": "common" if both else ("omitted" if x else "added"),
            "old": u,
            "new": v,
            "diff": v - u,
            "lost": int(both and v < -EPS and u >= -EPS),
            "saved": int(both and u < -EPS and v >= -EPS),
            "worse": int(both and v < -EPS and v < u - EPS),
            "same_fill": int(
                both and x["start"] == y["start"] and x["fill"] == y["fill"]
            ),
            "stopped": int(
                both and y["tag"] in ("stop", "gap_stop") and v < -EPS and u > EPS
            ),
        }


def attribution(rows):
    z = {}
    for kind in ("common", "omitted", "added"):
        seq = [r for r in rows if r["group"] == kind]
        z[kind] = len(seq)
        z[kind + "_net"] = sum(r["diff"] for r in seq)
    for name in ("lost", "worse", "saved", "same_fill", "stopped"):
        z[name] = sum(r[name] for r in rows)
    z["gain"] = sum(r["diff"] for r in rows)
    return z


def details(book, lo, hi):
    z = book.trades
    median_of = lambda arr: median(arr) if z else 0
    amount = sum(
        x["fill"]
        * x["u"]
        * (
            x["end"] - x["start"] - (x["end"] - x["part"]) / 2
            if x["part"]
            else x["end"] - x["start"]
        )
        for x in z
    ) / (hi - lo)
    return {
        "stop_pct": median_of([100 * abs(x["stop"] / x["fill"] - 1) for x in z]),
        "median_nom": median_of([x["fill"] * x["u"] for x in z]),
        "mean_nom": amount,
        "anchored": sum(bool(x["anchor"]) for x in z),
        "tighter": sum(x["side"] * (x["stop"] - x["first_stop"]) > EPS for x in z),
        "stopped": sum(x["tag"] in ("stop", "gap_stop") and x["net"] < -EPS for x in z),
        "stoploss": sum(
            x["net"] for x in z if x["tag"] in ("stop", "gap_stop") and x["net"] < -EPS
        ),
        "avg_back": sum(x["back"] for x in z) / max(len(z), 1),
        "over100": sum(x["lots"] >= 100 for x in z),
        "over200": sum(x["lots"] >= 200 for x in z),
    }


def main(root, extra, dest):
    dest.mkdir()
    tabs = defaultdict(list)
    for w, cases, data, specs, lo, hi, modes, _ in sets(root, extra):
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for mode, kw in modes.items():
            books = {}
            for arm in ARMS:
                key = {"window": w, "mode": mode, "arm": arm}
                rule = Timer(arm="extend", **kw)
                ps = [p for p in cases[arm] if p.origin >= lo and p.t < hi]
                b = run(ps, data, specs, rates, rule, lo, hi, trade_type=Position)
                info, months = metrics(b)
                if rule.bar == 60:
                    require(info["gaps"] == 0 and not b.reasons["gap"])
                books[arm] = b.trades
                tabs["accounts"].append(
                    {**key, "names": len(data), **info, **details(b, lo, hi)}
                )
                tabs["months"].extend(
                    dict(**key, month=k, net=v) for k, v in months.items()
                )
                tabs["trades"].extend({**key, **z} for z in b.trades)
                tabs["orders"].extend(
                    {**key, "base": "", "nominal": "", "risk": "", "reserve": "", **z}
                    for z in b.log
                )
                if w in ("full", "recent"):
                    tabs["days"].extend({**key, **day} for day in b.days)
                if arm == "ref":
                    continue
                other = {
                    "wait": ("wait_wide",),
                    "gate": ("gate_wide", "wait"),
                    "gate_wide": ("wait_wide",),
                }
                for against in ("ref", *other.get(arm, ())):
                    rows = list(delta(books[against], books[arm]))
                    tabs["pairs"].extend(
                        dict(**key, against=against, **z) for z in rows
                    )
                    tabs["impact"].append(
                        dict(**key, against=against, **attribution(rows))
                    )
        print(w, list(modes), flush=True)
    for k, v in tabs.items():
        export(dest / (k + ".csv"), v)
    print({k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
