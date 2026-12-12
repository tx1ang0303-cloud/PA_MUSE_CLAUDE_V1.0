"""Independent volume-weighted execution checks, with explicit time and order bounds."""

import argparse
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np

from compare import loadcsv
from verify_minute import require, same


def average(book, d, size, bound=None):
    a = np.array(book["asks" if d > 0 else "bids"])
    require(np.all(a > 0) and np.all(np.diff(a[:, 0]) * d > 0))
    if bound is not None:
        a = a[a[:, 0] * d <= d * bound]
    if not len(a) or a[:, 1].sum() < size * (1 - 1e-10):
        return None
    units = np.diff(np.minimum(np.cumsum(a[:, 1]), size), prepend=0)
    return float(units @ a[:, 0] / size)


def test_size(p, b, spec, book, qty, old):
    d = int(p["side"])
    collar = float(old["entry"])
    entry = average(book, d, qty, collar)
    unwind = average(book, -d, qty)
    if entry is None or unwind is None:
        return False
    t = float(spec["tickSz"])
    buffer = max(0.001 * float(p["entry"]), 2 * d * (collar - unwind))
    adverse = d * math.floor((d * float(p["stop"]) - buffer) / t + 1e-10) * t
    face = float(spec["ctVal"]) * qty
    risk = face * (d * (collar - adverse) + 0.0014 * (collar + adverse))
    margin = face * max(
        float(p["entry"]) * 1.001, book["asks" if d > 0 else "bids"][0][0]
    )
    if (
        adverse <= 0
        or risk > float(old["risk"]) + 1e-9
        or margin > float(old["margin"]) + 1e-9
    ):
        return False
    if b:
        same(risk, b["reserved"])
        same(margin, b["margin"])
    return True


def audit_one(t, r, variant, p, spec, books, lag):
    d = int(t["side"])
    k = t["key"]
    before = float(t["qty"])
    size = float(r["qty"])
    require(0 <= size <= before)
    unit = Decimal(spec["lotSz"]) * 2
    shot = books[k, "entry", lag]
    entry_time = shot["at"]
    live = entry_time < (int(t["signal"]) + 900) * 1000 and (
        variant == "" or entry_time - shot["last"] <= 1000
    )
    if variant == "_guard":
        if size:
            require(
                live
                and Decimal(r["qty"]) % unit == 0
                and Decimal(r["qty"]) >= 2 * Decimal(spec["minSz"])
            )
            require(test_size(p, r, spec, shot, size, t))
        trial = float(max(Decimal(r["qty"]) + unit, Decimal(spec["minSz"]) * 2))
        if live and trial <= before:
            require(not test_size(p, None, spec, shot, trial, t))
    else:
        filled = live and average(shot, d, before, float(t["entry"])) is not None
        require((size == before) if filled else size == 0)
    require(int(r["rejected"]) == int(not size))
    if not size:
        same(r["net"], 0)
        same(r["stress"], 0)
        return
    price = average(shot, d, size, float(t["entry"]))
    weight = 0.5 if int(t["first"]) else 1.0
    exit_price = average(books[k, "exit", lag], -d, size * weight) * weight
    if weight == 0.5:
        exit_price += 0.5 * average(books[k, "first", lag], -d, size / 2)
    mult = float(spec["ctVal"])
    funding = float(t["carry_r"]) * float(t["unit"])
    fee = 0.0007 * (price + exit_price)
    gross = (exit_price - price) * d - funding
    same(r["net"], (gross - fee) * mult * size)
    same(r["stress"], (gross - 2 * fee) * mult * size)
    require(int(r["excess"]) == int(float(r["stress"]) < -float(t["risk"]) - 1e-8))
    require(
        int(r["resized_excess"])
        == int(
            variant == "_guard" and float(r["stress"]) < -float(r["reserved"]) - 1e-8
        )
    )


def verify(src, depth, prior, output):
    data = json.loads(depth.read_text())
    meta = json.loads((src / "specs.json").read_text())
    plans = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    diagnostics = loadcsv(output / "depth_audit.csv")
    by = {(r["key"], r["leg"], int(r["lag"])): r for r in diagnostics}
    require(len(diagnostics) == len(by) == 3 * len(data) == 834)
    books = {}
    total = Counter()
    for item in data:
        r = item["row"]
        p = plans[r["key"]]
        tick = item["ticks"]
        d = int(p["side"])
        kind = r["kind"]
        base = int(r["time"]) * 1000
        a = np.array(tick)
        require(((a[:, 0] >= base) & (a[:, 0] < base + 60000)).all())
        same(
            r["turnover"], float(a[:, 2] @ a[:, 3]) * float(meta[p["symbol"]]["ctVal"])
        )
        px = float(r["px"])
        if kind == "entry":
            touch = (a[:, 2] - float(p["entry"])) * d >= 0
        elif kind == "stop":
            touch = (a[:, 2] - px) * d <= 0
        elif kind in ("target", "first"):
            touch = (a[:, 2] - px) * d >= 0
        else:
            require(kind in ("time", "gap_stop", "crossed_guard"))
            touch = np.ones(len(a), dtype=bool)
        when = int(min(a[touch, 0]))
        require(when == item["trigger"])
        if kind != "entry":
            d = -d
        for b in item["shots"]:
            lag = b["at"] - when
            key = r["key"], r["leg"], lag
            require(
                lag in [50, 250, 1000]
                and b["snapshot"] <= b["last"] < b["at"]
                and b["symbol"] == r["symbol"]
            )
            books[key] = b
            q = float(r["qty"])
            v = by[key]
            execution = average(b, d, q)
            if execution is None:
                require(not v["price"])
            else:
                same(execution, v["price"])
            offered = average(b, d, q, px)
            require((offered is not None) == (v["status"] == "covered"))
            total["books"] += 1
    require(set(books) == set(by))
    summary = json.loads((output / "impact.json").read_text())
    for key in [
        "all_base",
        "all_mirror",
        "all_shared",
        "all_inside",
        "all_supported",
        "all_aligned",
        "G26_shared",
    ]:
        ref = {
            r["key"]: r
            for r in loadcsv(prior / (key + ".csv"))
            if key == "G26_shared" or r["market"] == "stock"
        }
        for lag in [50, 250, 1000]:
            for variant in ["", "_fresh", "_guard"]:
                z = loadcsv(output / (key + variant + "_" + str(lag) + ".csv"))
                require(len(z) == len(ref) and {r["key"] for r in z} == set(ref))
                for r in z:
                    t = ref[r["key"]]
                    audit_one(
                        t, r, variant, plans[t["key"]], meta[t["symbol"]], books, lag
                    )
                    total["priced"] += 1
                info = summary[str(lag)][key + variant]
                for tag in info:
                    if tag == "n":
                        require(info[tag] == len(z))
                    else:
                        same(info[tag], math.fsum(float(r[tag]) for r in z))
    total["legs"] = len(data)
    unique = {(r["row"]["symbol"], r["row"]["time"]): r["ticks"] for r in data}
    total["prints"] = sum(len(x) for x in unique.values())
    total["minutes"] = len(unique)
    require(
        all(unique[r["row"]["symbol"], r["row"]["time"]] == r["ticks"] for r in data)
    )
    for k, leg, lag in books:
        if leg == "entry":
            continue
        if (k, "entry", lag) in books:
            require(books[k, "entry", lag]["at"] < books[k, leg, lag]["at"])
    return dict(total)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ["src", "depth", "prior", "out", "report"]:
        cli.add_argument(k, type=Path)
    x = cli.parse_args()
    scores = verify(x.src, x.depth, x.prior, x.out)
    with x.report.open("x") as f:
        json.dump(scores, f, indent=1)
    print(scores)
