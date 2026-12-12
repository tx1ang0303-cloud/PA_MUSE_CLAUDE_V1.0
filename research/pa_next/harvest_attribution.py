"""Per-half accounting and hindsight diagnostics. Never imported into the manager."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from harvest import MODES
from verify_minute import require, same


def parts(e, qty, bp, a, f):
    start = e["entry_time"]
    end = e["exit_end"]
    i, j = a[:, 0].searchsorted([start, end])
    t, o, h, l, c, v = a[i:j].T
    d = e["side"]
    x = e["entry"]
    sale = e["trim"] or e["first"] or int(t[-1])
    first = e["trim_px"] if e["trim"] else e["half"] if e["first"] else e["final_px"]
    charge = np.zeros(len(t))
    for time, fee in f[(f[:, 0] > start) & (f[:, 0] < end)]:
        k = int((time - start) // 60)
        require(t[k] == time)
        charge[k] = o[k] * d * fee
    paid = charge.cumsum()

    def value(px, carry):
        return 0.5 * qty * (d * (px - x) - bp * 0.0001 * (px + x) - carry)

    at = int((sale - start) // 60)
    left = value(first, paid[at])
    right = value(e["final_px"], paid[-1])
    same(
        left + right,
        qty * e["unit"] * (e["gross_r"] - e["cost_r"] * bp / 7 - e["carry_r"]),
    )
    # Allow even unreachable extremes on subsequent bars. Do not include
    # entry-minute highs/lows that could predate the fill. The original sale
    # is always an option. The runner and full account path stay frozen.
    m = (t > start) & (v > 0) & (t <= sale)

    def upper(price):
        return max(left, float(np.max(value(price, paid)[m], initial=-np.inf))) + right

    return dict(
        first=float(left),
        runner=float(right),
        best_open=upper(o),
        best_extreme=upper(h if d == 1 else l),
    )


def aggregate(fixed, orders, peak, original, results, bp):
    base = {v["key"]: float(v["net"]) for v in original}
    actual = {v["key"]: float(v["net"]) for v in orders}
    peers = {r["key"]: r for r in fixed}
    require(base.keys() == peers.keys())
    sums = lambda digits: math.fsum(float(r[digits]) for r in fixed)
    first, runner = sums("first"), sums("runner")
    same(first + runner, sums("net"))
    adjusted = math.fsum(
        actual[k] - peers[k]["net"] for k in sorted(actual.keys() & base.keys())
    )
    skipped = -math.fsum(peers[k]["net"] for k in sorted(base.keys() - actual.keys()))
    new = math.fsum(actual[k] for k in sorted(actual.keys() - base.keys()))
    same(first + runner + adjusted + skipped + new, results["net"])
    red = lambda r: peak[r["key"]] > 1e-8 and base[r["key"]] < 0
    groups = {}
    for name, predicate in (
        ("winner", lambda r: base[r["key"]] > 0),
        ("positive_loss", red),
        ("other", lambda r: base[r["key"]] <= 0 and not red(r)),
    ):
        g = [r for r in fixed if predicate(r)]
        groups[name] = dict(
            n=len(g),
            old=math.fsum(base[r["key"]] for r in g),
            same_qty=math.fsum(r["net"] for r in g),
            saved=sum(r["net"] >= 0 and base[r["key"]] < 0 for r in g),
            flipped=sum(r["net"] < 0 and base[r["key"]] > 0 for r in g),
        )
    return dict(
        first=first,
        runner=runner,
        net=first + runner,
        first_upper_open=sums("best_open"),
        first_upper_extreme=sums("best_extreme"),
        resized=adjusted,
        skipped=skipped,
        new=new,
        groups=groups,
    )


def attribute(src, bank, modes, study, out):
    periods, _, _, pools = load(src, bank)
    entries = json.loads((modes / "events.json").read_text())
    results = json.loads((study / "summary.json").read_text())
    summary = {}
    out.mkdir()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for bp in (7, 14, 19):
            reference = loadcsv(study / f"staged_{bp}_0_trades.csv")
            peaks = {
                v["key"]: float(v["peak"])
                for v in loadcsv(study / f"staged_{bp}_0_peaks.csv")
            }
            for mode in MODES:
                name = f"{mode}_{bp}_0"
                fixed = []
                orders = loadcsv(study / (name + "_trades.csv"))
                for r in reference:
                    k, s = r["key"], r["symbol"]
                    a, f = tape.prices(periods[k], s)
                    q = float(r["qty"]) * float(tape.meta[s]["ctVal"])
                    e = entries[mode][k]
                    z = parts(e, q, bp, a, f)
                    net = z["first"] + z["runner"]
                    if mode == "staged":
                        same(net, r["net"])
                    fixed.append(
                        dict(
                            key=k,
                            symbol=s,
                            signal=r["signal"],
                            market=r["market"],
                            net=net,
                            prior=float(r["net"]),
                            change=net - float(r["net"]),
                            original_peak=peaks[k],
                            **z,
                            action=e.get("early", "reference"),
                            decision=e.get("decision", 0),
                            sale=e["trim"] or e["first"],
                            end=e["exit_end"],
                        )
                    )
                export(out / (name + ".csv"), fixed)
                summary[name] = aggregate(
                    fixed, orders, peaks, reference, results[name], bp
                )
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=1))
    for mode in MODES:
        x = summary[mode + "_14_0"]
        print(
            mode,
            *(
                round(x[v], 4)
                for v in ("first", "runner", "net", "resized", "skipped", "new")
            ),
        )


if __name__ == "__main__":
    import sys

    attribute(*map(Path, sys.argv[1:]))
