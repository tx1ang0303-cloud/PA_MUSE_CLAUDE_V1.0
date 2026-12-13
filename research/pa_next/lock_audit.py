"""Independent read-back of posted cash, L2 executions, attribution and failure gates."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from chain_study import cohorts, iso
from compare import loadcsv
from depth_extract import DELAYS
from depth_verify import average
from lock_study import FEES, MODES, SCOPES, tag
from verify_minute import require, same


def attribution(base, fills, rule):
    a = {r["key"]: r for r in base}
    b = {r["key"]: r for r in fills}
    shared = sorted(a.keys() & b.keys())
    plus = sorted(b.keys() - a.keys())
    minus = sorted(a.keys() - b.keys())
    effects = dict(
        same_qty=math.fsum(float(r[rule]) - float(r["net"]) for r in base),
        size=math.fsum(float(b[k]["net"]) - float(a[k][rule]) for k in shared),
        removed=-math.fsum(float(a[k][rule]) for k in minus),
        entered=math.fsum(float(b[k]["net"]) for k in plus),
    )
    net = math.fsum(float(v["net"]) for v in fills) - math.fsum(
        float(v["net"]) for v in base
    )
    same(net, math.fsum(effects.values()))
    return dict(
        shared=len(shared), extra=len(plus), skipped=len(minus), **effects, delta=net
    )


def verify_book(orders, fills, quotes, shots, mode, lag):
    trades = {r["key"]: r for r in fills if r["market"] == "stock"}
    intent = {r["key"]: r for r in orders}
    left = {}
    outcomes = Counter()
    for r in quotes:
        leg, k = r["leg"], r["key"]
        entry = leg == "entry"
        shot = shots[k, mode, leg, lag]
        require(shot["at"] == int(r["time"]) and 0 < shot["at"] - shot["last"] <= 1000)
        size = float(r["qty"])
        raw = trades.get(k)
        sign = int(k.split("/")[-1])
        price = average(
            shot, sign if entry else -sign, size, float(r["planned"]) if entry else None
        )
        if entry:
            same(size, intent[k]["qty"])
            outcomes[r["status"]] += 1
            if r["status"] != "fill":
                require(not raw and int(intent[k]["filled"]) == 0)
                if r["status"] == "cross_minute":
                    require(mode in ("return", "early") and shot["at"] % 60000 < lag)
                else:
                    require(price is None)
                continue
            require(shot["at"] % 60000 >= lag)
            left[k] = size
        else:
            require(k in left)
            left[k] -= size
        require(raw and r["status"] == "fill")
        same(price, r["vwap"])
        same(
            price,
            raw[
                {
                    "entry": "entry",
                    "exit": "final_px",
                    "first": "half",
                    "trim": "trim_px",
                }[leg]
            ],
        )
    require(set(left) == set(trades) and all(abs(x) < 1e-9 for x in left.values()))
    return outcomes


def review(out, depth, ref):
    results = json.loads((out / "summary.json").read_text())
    starts = loadcsv(out / "starts.csv")
    require(len(starts) == 261)
    shots = {}
    for rec in json.loads(depth.read_text()):
        r = rec["row"]
        for lag, shot in zip(DELAYS, rec["shots"], strict=True):
            shots[r["key"], r["rule"], r["leg"], lag] = shot
    expected = {
        tag(s, m, bp, lag)
        for s in SCOPES
        for m in MODES
        for bp in FEES
        for lag in ((0, *DELAYS) if s == "all" else (0,))
    }
    require(set(results) == expected)
    checks = Counter()
    movement = {}

    def read(n, s):
        return loadcsv(out / (n + "_" + s + ".csv"))

    for name, r in results.items():
        s, m, bp, lag = name.split("_")
        lag = int(lag)
        trades = read(name, "trades")
        orders = read(name, "orders")
        journal = read(name, "book")
        receipt = defaultdict(float)
        for v in journal:
            receipt[v["key"]] += float(v["change"])
        require(set(receipt) == {e["key"] for e in trades} and len(trades) == r["n"])
        for e in trades:
            same(receipt[e["key"]], e["net"])
        same(math.fsum(receipt.values()), r["net"])
        same(math.fsum(x for x in receipt.values() if x < 0), r["debit"])
        same(min([0.0, *receipt.values()]), r["min_trade"])
        same(float(read(name, "cash")[-1]["cash"]), 500 + r["net"])
        require(
            r["counts"]["peak_slots"] <= 5
            and r["max_single"] <= 0.0025 + 1e-10
            and r["max_total"] <= 0.0125 + 1e-10
        )
        checks["accounts"] += 1
        checks["cash_rows"] += len(journal)
        if lag:
            outcomes = verify_book(orders, trades, read(name, "quotes"), shots, m, lag)
            require(
                outcomes["fill"] == r["markets"]["stock"]["n"]
                and outcomes["insufficient"] == r["counts"].get("book_reject", 0)
            )
            checks["entry_checks"] += sum(outcomes.values())
        elif m != "staged":
            movement[name] = attribution(read(tag(s, "staged", bp), "pairs"), trades, m)
        elif s == "old":
            for kind in ("cash", "orders", "book", "peaks", "limits"):
                before = ref / f"focus_staged_floor_book_{bp}_{kind}.csv"
                require(
                    before.read_bytes() == (out / f"{name}_{kind}.csv").read_bytes()
                )
                checks["baseline_files"] += 1
    gates = {}
    for mode in MODES:
        rolls = {}
        for bp in FEES:
            a = [v for v in starts if v["bp"] == str(bp) and v["mode"] == mode]
            require([r["start"] for r in a] == list(map(iso, cohorts())))
            same(a[0]["net"], results[tag("all", mode, bp)]["net"])
            rolls[bp] = sum(float(v["net"]) > 0 for v in a)
        if mode == "staged":
            gates[mode] = dict(starts=rolls)
            continue
        primary = [
            (results[tag(s, mode, 14)], results[tag(s, "staged", 14)]) for s in SCOPES
        ]
        full = primary[-1][0]
        tests = dict(
            positive_all_fees=all(
                results[tag(s, mode, b)]["net"] > 0
                for s in ("all", "added")
                for b in FEES
            ),
            starts=rolls[14] == len(cohorts()),
            markets=all(m["excluding_best"] > 0 for m in full["markets"].values()),
            weekly=all(x["lower"] > 0 for x, _ in primary),
            paired=all(x["difference"]["lower"] > 0 for x, _ in primary),
            fewer_turns=all(
                x["positive_to_loss"] < y["positive_to_loss"] for x, y in primary
            ),
            worst=all(x["min_trade"] >= y["min_trade"] - 1e-8 for x, y in primary),
            losses=all(x["debit"] >= y["debit"] - 1e-8 for x, y in primary),
            drawdown=all(x["dd"] <= y["dd"] + 1e-10 for x, y in primary),
            floor=not any(r["breaches"] for r in results.values())
            and not any(int(r["breaches"]) for r in starts),
        )
        gates[mode] = dict(starts=rolls, tests=tests, pass_research=all(tests.values()))
    return dict(checks=checks, attribution=movement, gates=gates)


if __name__ == "__main__":
    import sys

    out, depth, ref, file = map(Path, sys.argv[1:])
    report = review(out, depth, ref)
    with file.open("x") as w:
        json.dump(report, w, indent=1, sort_keys=True, allow_nan=False)
    print(report["checks"], report["gates"])
