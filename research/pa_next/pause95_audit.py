"""Independent pre-close reconstruction and cash/price checks from the archives."""

import itertools
import sys
from collections import defaultdict
from math import ceil, floor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from boost92_data import load as annual
from compare import export, loadcsv
from edge93_audit import bars, execution, peak, proposal
from edge93_data import load as newer
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_signal import PAUSES, check
from tranche90_audit import inspect
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def leadership(data, specs, dt, market):
    trades = []
    for s, (a, _) in data.items():
        if specs[s]["market"] != market:
            continue
        x = bars(a, dt - 86400, dt)
        if len(x) == 96 and x[:, 5].sum() > 0:
            trades.append((-x[:, 5].sum(), s))
    eligible = []
    for ix, (_, s) in enumerate(sorted(trades)[:24], 1):
        x = bars(data[s][0], dt - 15 * 86400, dt)
        if len(x) != 1440:
            continue
        seq = []
        for i in range(0, 1440, 96):
            b = x[i : i + 96]
            active = b[b[:, 5] > 0]
            if not len(active):
                if i > 0:
                    break
                active = b[:1]
            seq.append((max(active[:, 2]), min(active[:, 3]), active[-1, 4]))
        if len(seq) != 15:
            continue
        length = sum(
            max(v[0], p[2]) - min(v[1], p[2]) for p, v in itertools.pairwise(seq)
        )
        if length <= 0:
            continue
        mom = float((seq[-1][2] - seq[0][2]) / length)
        sg = 1 if mom > 0 else -1
        a, b = seq[-6:-3], seq[-3:]
        ok = (
            sg * (b[-1][2] - a[-1][2]) > 0
            and sg * (max(v[0] for v in b) - max(v[0] for v in a)) > 0
            and sg * (min(v[1] for v in b) - min(v[1] for v in a)) > 0
        )
        eligible.append((mom, s, ix, ok))
    n = len(eligible)
    return {
        s: (v, n - k if v > 0 else k + 1, ix, n)
        for k, (v, s, ix, ok) in enumerate(sorted(eligible))
        if ok
    }


def confirm(z, a, tick, lead):
    stamp = int(z["initial"])
    d = int(z["side"])
    v, pos, liq, n = lead[z["s"]]
    close(v, float(z["momentum"]))
    require(
        n >= 8
        and pos <= n // 2
        and (pos, liq, n) == tuple(int(z[k]) for k in ("rank", "liquidity", "count"))
    )

    def read(back):
        b = bars(a, stamp - (back + 1) * 14400, stamp - back * 14400)
        require(len(b) == 16 and b[-1, 5] > 0)
        b = b[b[:, 5] > 0]
        return (b[0, 1], max(b[:, 2]), min(b[:, 3]), b[-1, 4])

    c, b, m, p = map(read, range(4))

    def contained(x, y):
        return x[1] <= y[1] and x[2] >= y[2] and (x[1], x[2]) != (y[1], y[2])

    require(all(x[1] > x[2] for x in (p, m, b, c)) and contained(c, b))
    if contained(b, m):
        label = "ii"
        outer = 2
    else:
        require(b[1] > m[1] and b[2] < m[2] and contained(m, p))
        label = "ioi"
        outer = 1
    if d * v < 0:
        k = 1 if d < 0 else 2
        require(
            -d * read(outer)[k]
            > max(-d * read(i)[k] for i in range(outer + 1, outer + 19))
        )
        label = "flip_" + label
    require(z["source"] == label and z["flag"] == "False")
    require(d * (c[3] - c[0]) > 0 and d * (2 * c[3] - c[1] - c[2]) >= -1.0e-12 * c[3])
    up, dn = (1, 2) if d == 1 else (2, 1)
    close(float(z["entry"]), d * (ceil(d * c[up] / tick - 1.0e-7) + 1) * tick)
    close(float(z["stop"]), d * (floor(d * b[dn] / tick + 1.0e-7) - 1) * tick)
    close(float(z["level"]), c[up])
    close(
        float(z["score"]),
        (n - pos) / (n - 1) + abs(v) + (c[3] - c[dn]) / (c[up] - c[dn]),
    )
    t = int(z["t"])
    require(t == stamp + 900 * (z["mode"] == "delay") and t < stamp + 28800)
    e = float(z["entry"])
    stop = float(z["stop"])
    require(d * (e - stop) >= 0.012 * e and min(e, stop) > 0)
    if t > stamp:
        q = bars(a, stamp, t)
        require(
            len(q) == 1
            and (
                q[0, 5] <= 0
                or (d * q[0, up + 1] < d * e and d * q[0, dn + 1] > d * stop)
            )
        )


def first_touch(r, a):
    t, start, d = map(int, [r["t"], r["start"], r["side"]])
    step = 60 if "minute" in r["mode"] else 900
    x = bars(a, t, start + step)
    require(len(x) * step == start + step - t and x[-1, 5] > 0)
    x = x[x[:, 5] > 0]
    e = float(r["entry"])
    stop = float(r["stop"])
    above = d * x[:, 2 if d == 1 else 3]
    below = d * x[:, 3 if d == 1 else 2]
    require(
        np.all(above[:-1] < d * e)
        and np.all(below[:-1] > d * stop)
        and above[-1] >= d * e
    )
    op = x[-1, 1]
    require(d * (op - stop) > 0 and d * (op - e) <= e * 0.0005 + 1.0e-12)
    close(float(r["fill"]), d * max(d * e, d * op))
    if below[-1] <= d * stop:
        require(int(r["end"]) == start + step and r["tag"] == "stop")


def main(parent, folder, books, dest):
    check()
    dest.mkdir()
    data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    rows = loadcsv(books / "signals.csv")
    names = sorted({z["s"] for z in rows if "minute" in z["mode"]})
    minute = load(
        parent, folder / "minutes", data, [SimpleNamespace(s=s, t=0) for s in names]
    )
    extra = {w: d for w, _, d, *_ in pairs(parent)}
    foreign = {
        "transfer": transfer(folder / "external"),
        "annual": annual(folder / "year22"),
        "next": newer(folder / "year23"),
        "fresh": fresh(folder / "year24"),
        "side": side(folder / "side22"),
    }

    series = {
        pool: panel(parent / "raw/baseline", parent / "raw/outside", pool)[0]
        for pool in ("original", "outside")
    }
    series.update(foreign)
    series["joint"] = data

    def source(z):
        return extra[z["window"]] if z["pool"] == "paired" else series[z["pool"]]

    leads = {}

    def key(z):
        return tuple(z[k] for k in ("pool", "window", "mode", "arm", "s", "t"))

    proposals = {}
    totals = defaultdict(lambda: [0, 0, 0])
    for z in rows:
        k = key(z)
        require(k not in proposals)
        s = z["s"]
        tick = float(specs[s]["tickSz"])
        src = source(z)
        if z["source"] in PAUSES:
            dt = (int(z["initial"]) + 28800) // 86400 * 86400 - 28800
            keyday = (id(src), dt, z["m"])
            if keyday not in leads:
                leads[keyday] = leadership(src, specs, dt, z["m"])
            confirm(z, src[s][0], tick, leads[keyday])
        else:
            proposal({**z, "arm": "bank"}, src[s][0], tick)
        proposals[k] = z
        totals[k[:4]][0] += 1
    for z in loadcsv(books / "trades.csv"):
        k = key(z)
        feed = minute if "minute" in z["mode"] else source(z)
        s = z["s"]
        execution(z, proposals[k], feed[s][0], float(specs[s]["tickSz"]))
        require(z["source"] == proposals[k]["source"])
        if z["source"] in PAUSES:
            first_touch(z, feed[s][0])
            totals[k[:4]][2] += 1
        totals[k[:4]][1] += 1
        peak(z, *feed[s])
        inspect({**z, "arm": "brake_bank"}, specs[s], source(z)[s][0], feed[s], {})
    result = [
        {
            "pool": p,
            "window": w,
            "mode": m,
            "arm": k,
            "plans": a,
            "fills": b,
            "pause_fills": c,
        }
        for (p, w, m, k), (a, b, c) in totals.items()
    ]
    export(dest / "audit.csv", result)
    print("plans, fills, pause fills", np.sum(list(totals.values()), axis=0))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
