"""Hindsight exit opportunity on unchanged clock entries. Not a trading rule."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from trend70_data import LAST, date
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_audit import close
from wave71_rank import DAY


def path(r, a, rates, end):
    """Count favorable extrema before or on the original stop bar. Include skip at zero."""
    t = int(r["start"])
    width = 900
    fee = 0.0019 if r["mode"] == "stress" else 0.0014
    d = int(r["side"])
    e, u, stop = map(float, [r["fill"], r["u"], r["stop"]])
    top, low = (2, 3) if d > 0 else (3, 2)
    b = a[slice(*a[:, 0].searchsorted([t, min(t + 3 * DAY, end)]))]
    require(b[0, 0] == t and b[0, 5] > 0)
    best = day_best = paid = 0.0
    reached = stopped = 0
    flag = ""
    prev = None
    alive = []
    for i, x in enumerate(b):
        stamp = t + i * width
        if stamp != x[0]:
            flag = "gap"
            break
        if i:
            paid += d * rates.get(stamp, 0.0) * prev
        if x[5] <= 0:
            continue
        prev = x[4]
        candidate = u * (d * (x[top] - e) - fee * (e + x[top]) - paid)
        if candidate > best:
            best = candidate
            reached = stamp
        if stamp < t + DAY:
            day_best = best
        alive.append((stamp, x[top], paid))
        if d * (x[low] - stop) <= 0:
            stopped = stamp + width
            break
    # Reconcile using the equivalent signed sale/purchase cash flows.
    times, px, carry = np.asarray(alive).T
    gross = d * u * px - d * u * e
    net = gross - u * (px + e) * fee - u * carry
    close(best, max(0.0, max(net)))
    close(day_best, max(0.0, max(net[times < t + DAY])))
    require(0 <= day_best <= best + 1e-8)
    return {
        "best24": day_best,
        "best72": best,
        "peak_at": reached,
        "stop_bar": stopped,
        "coverage": flag or ("end" if not stopped and t + 3 * DAY > end else "ok"),
    }


def main(parent, source, dest):
    dest.mkdir()
    all_rows = [
        x
        for x in loadcsv(source / "trades.csv")
        if x["arm"] == "clock"
        and x["window"] in ("full", "recent")
        and x["mode"] in ("base", "stress")
    ]
    out = []
    monthly = defaultdict(list)
    for pool in POOLS:
        data, _, _ = panel(parent / "raw/baseline", parent / "raw/outside", pool)
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for r in all_rows:
            if r["pool"] != pool:
                continue
            s = r["s"]
            group = (pool, r["window"], r["mode"], date(int(r["start"]))[:7])
            v = path(r, data[s][0], rates[s], LAST)
            row = dict(
                pool=pool,
                window=r["window"],
                mode=r["mode"],
                month=group[-1],
                s=s,
                t=r["t"],
                start=r["start"],
                side=r["side"],
                fill=r["fill"],
                stop=r["stop"],
                lots=r["lots"],
                stage="tp" if int(r["tp"]) else "be" if int(r["be"]) else "before",
                peak=float(r["peak"]),
                net=float(r["net"]),
                **v,
            )
            out.append(row)
            monthly[group].append(row)
    require(len(out) == len(all_rows))
    result = []
    for (p, w, m, mm), rs in sorted(monthly.items()):
        result.append(
            dict(
                pool=p,
                window=w,
                mode=m,
                month=mm,
                fills=len(rs),
                gaps=sum(x["coverage"] == "gap" for x in rs),
                truncated=sum(x["coverage"] == "end" for x in rs),
                **{
                    k: sum(x[k] for x in rs)
                    for k in ("peak", "net", "best24", "best72")
                },
            )
        )
    export(dest / "paths.csv", out)
    export(dest / "months.csv", result)
    print(len(out), len(result))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
