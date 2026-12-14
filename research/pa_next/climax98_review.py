"""Cross-check only prior settled stress trades authorize today's additional plans."""

import sys
from collections import defaultdict
from pathlib import Path

from boost92_review import group
from climax98_signal import KINDS
from compare import export, loadcsv
from pause95_review import major
from verify_minute import require
from wave71_audit import close


def main(series, lag, rolling, dest):
    dest.mkdir()
    ledger = group(series, "trades")
    signals = group(series, "signals")
    history = defaultdict(list)
    for r in loadcsv(lag / "history.csv"):
        p, w = r["pool"], r["window"]
        ref = (
            w
            if p == "paired"
            else ("year" if w in ("year", "first", "second") else "full")
        )
        require(ref == r["reference"])
        t = int(r["t"])
        rows = ledger[p, ref, "stress", r["source"]]
        done = [q for q in rows if t > int(q["end"]) >= t - 7776000]
        profits = sorted(float(q["net"]) for q in done)
        close(sum(profits), float(r["net"]))
        close(profits[-1] if done else 0.0, float(r["best_trade"]))
        require(
            len(done) == int(r["closed"])
            and max((int(v["end"]) for v in done), default=0) == int(r["last"]) < t
        )
        score = sum(profits[:-1])
        valid = len(profits) >= 5 and score > 1e-8
        close(score if valid else 0, float(r["rank"]))
        if valid:
            history[p, w, t].append((-score, r["source"]))
    forecasts = group(rolling, "signals")
    books = group(rolling, "accounts")
    controls = group(series, "accounts")
    comparisons = group(rolling, "pairs")
    results = []
    for k, seq in books.items():
        p, w, m, a = k
        ref = p, w, m, "base"
        base = controls[ref][0]
        row = seq[0]
        comp = comparisons[k][0]
        if a == "base":
            require(base == row and forecasts[k] == signals[ref])
            continue
        h = {"pool": p, "window": w, "mode": m, "arm": a}
        expected = {(z["s"], z["initial"]): z | h for z in signals[ref]}
        held = {(z["s"], z["initial"]) for z in signals[p, w, "base", "base"]}
        other = []
        for kind in KINDS:
            for z in signals[p, w, m, kind]:
                t = int(z["initial"])
                midnight = t - (t + 28800) % 86400
                scores = sorted(history[p, w, midnight])
                if kind in {s for _, s in (scores[:1] if a == "best" else scores)}:
                    other.append(z)
        for z in sorted(other, key=lambda z: (-float(z["score"]), z["source"])):
            key = z["s"], z["initial"]
            if key not in held:
                expected.setdefault(key, z | h)
        require(len(expected) == len(forecasts[k]))
        require(expected == {(z["s"], z["initial"]): z for z in forecasts[k]})
        good = (
            float(row["net"]) > 0
            and float(row["change_net"]) > 1e-8
            and float(row["change_worst"]) >= -1e-8
            and float(row["change_dd"]) <= 1e-8
            and float(row["change_back"]) <= 1e-8
            and int(row["positive_loss"]) <= int(base["positive_loss"])
            and int(comp["worse"]) == 0
            and float(comp["new_net"]) >= -1e-8
            and float(row["addon_net"]) >= -1e-8
        )
        focus = major(p, w, m) or (
            p in ("side23", "side24") and m in ("base", "stress")
        )
        results.append({**row, **comp, "major": int(focus), "pass": int(good)})
    require(len(results) == 246)
    export(dest / "review.csv", results)
    print(len(books), "lagged books, verified")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
