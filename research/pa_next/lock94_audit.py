"""Independent, order-aware replay of stop changes from original OHLC and fee records."""

import json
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
from lock94_trade import check
from tranche90_audit import inspect
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def verify(z, data, tick):
    events = json.loads(z["locks"])
    headroom = 0.0005 if z["arm"] in ("renew", "mid", "late") else 0.0001
    kind = z["arm"]
    if kind == "bank":
        require(not events)
        return 0
    a, f = data
    start, end, d, part, be = map(
        int, [z[k] for k in ("start", "end", "side", "part", "be")]
    )
    e, qty, stop = map(float, [z[k] for k in ("fill", "u", "stop")])
    r = d * (e - stop)
    fee, slip = (0.0019, 1 - d * 0.0005) if "stress" in z["mode"] else (0.0014, 1.0)
    step = 60 if "minute" in z["mode"] else 900
    # A first cut, 1R trigger or actual exit excludes that close.
    limit = min(i for i in (end, part, be) if i)
    feed = bars(a, start, end)
    last = stop
    charged = 0.0
    funding = bars(f, start + 1, limit)
    i = 0
    n = 0
    buf = []
    extended = int(z["extended"])
    peak20 = 0.0
    if extended:
        require(extended == start + 72000)
    for t in range(start // 900 * 900 + 900, limit - 900, 900):
        stamp = t + 900
        ix, jx = feed[:, 0].searchsorted([t, stamp])
        b = feed[ix:jx]
        if len(b) * step != 900 or b[:, 5].min() <= 0:
            buf = []
            continue
        while i < len(funding) and funding[i, 0] < stamp:
            at, rate = funding[i]
            j = feed[:, 0].searchsorted(at) - 1
            while j >= 0 and feed[j, 5] <= 0:
                j -= 1
            require(j >= 0)
            charged += d * rate * feed[j, 4]
            i += 1
        c = d * b[-1, 4]
        if stamp % 14400 == 0 and c - d * e <= -r / 2:
            break

        def value(px, paid=charged):
            return d * (px - e) - fee * (px + e) - paid

        hi = b[:, 2].max() if d == 1 else -b[:, 3].min()
        lo = d * b[:, 3].min() if d == 1 else -b[:, 2].max()
        buf.append((hi, lo, c, value(b[-1, 4])))
        turn = down = False
        if len(buf) >= 3:
            left, middle = buf[-3:-1]
            turn = lo > middle[1] < left[1] and left[0] < c and middle[0] < c
            down = (
                c < d * b[0, 1]
                and c < middle[1]
                and c <= lo + (hi - lo) / 2
                and c < middle[2] < left[2]
            )
        if down and kind in ("mix", "leave") and (middle[3] > 0 or left[3] > 0):
            require(n < len(events) and events[n][:2] == [stamp, "open"])
            close(events[n][2], last)
            require(events[n][3] == 0 and z["tag"] == "crossed")
            later = feed[jx:]
            first = later[later[:, 5] > 0][0]
            require(first[0] + step == end)
            close(float(z["exit"]), first[1] * slip)
            n += 1
            break
        while extended and extended <= stamp:
            seq = bars(feed, start, extended)
            if len(seq) and seq[-1, 5] > 0 and seq[-1, 0] + step == extended:
                cost = 0.0
                for at, rate in funding:
                    if at >= extended:
                        break
                    p = seq[seq[:, 0] < at]
                    cost += d * rate * p[p[:, 5] > 0][-1, 4]
                now = seq[-1, 4]
                peak20 = max(peak20, value(now, cost))
                goal = (e * (d + fee) + cost + 0.5 * peak20) / (1 - d * fee) / slip
                proposed = round(d * ceil(goal / tick - 1e-7) * tick, 12)
                if d * (proposed - last) > 0:
                    if d * (now - proposed) < tick * (1 - 1e-7):
                        require(n == len(events) and z["tag"] == "crossed")
                        return n
                    last = proposed
            extended += 14400
        if turn and kind in ("mix", "swing"):
            signed = round(floor(middle[1] / tick + 1e-7) - 1) * tick
            why = "pivot"
        elif (
            kind == "first"
            or (kind == "half" and buf[-1][3] >= 0.5 * r)
            or (kind == "weak" and down)
            or (kind == "renew" and (n > 0 or buf[-1][3] >= r / 2))
            or (kind == "mid" and stamp - start >= 43200)
            or (kind == "late" and stamp - start >= 72000)
        ):
            needed = (e * (d + fee + headroom) + charged) / (1 - d * fee) / slip
            signed = ceil(needed / tick - 1e-7) * tick
            why = "base"
        else:
            continue
        x = round(d * signed, 12)
        if (
            x <= 0
            or c - d * x < tick * (1 - 1e-7)
            or d * (x - last) < tick * 0.99999
            or qty * (value(x * slip) - headroom * e) < -1e-10
        ):
            continue
        require(n < len(events) and events[n][:2] == [stamp, why])
        close(events[n][2], last)
        close(events[n][3], x)
        require(abs(events[n][3] - x) < tick * 1e-5)
        last = x
        n += 1
    require(n == len(events))
    if events:
        require(d * (float(z["floor"]) - last) >= -1e-7 * tick)
        for j, (ts, why, prev, x) in enumerate(events):
            if why == "open":
                continue
            until = events[j + 1][0] if j + 1 < n else limit
            a1 = bars(feed, ts, until)
            a1 = a1[a1[:, 5] > 0]
            bad = a1[d * a1[:, 3 if d > 0 else 2] <= d * x]
            if len(bad):
                require(
                    int(bad[0, 0]) + step == end and z["tag"] in ("gap_stop", "stop")
                )
                close(float(z["exit"]), d * min(d * bad[0, 1], d * x) * slip)
    return n


def main(parent, folder, books, dest):
    check()
    dest.mkdir()
    data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    rows = loadcsv(books / "signals.csv")
    names = sorted({z["s"] for z in rows if "minute" in z["mode"]})
    minute = load(
        parent, folder / "snapshot", data, [SimpleNamespace(s=s, t=0) for s in names]
    )
    extra = {w: d for w, _, d, *_ in pairs(parent)}
    foreign = {
        "transfer": transfer(folder / "external"),
        "annual": annual(folder / "year22"),
        "next": newer(folder / "year23"),
        "fresh": fresh(folder / "year24"),
    }

    def source(z):
        return (
            extra[z["window"]]
            if z["pool"] == "paired"
            else foreign.get(z["pool"], data)
        )

    def key(z):
        return tuple(z[k] for k in ("pool", "window", "mode", "arm", "s", "t"))

    proposals = {}
    totals = defaultdict(lambda: [0, 0, 0])
    for z in rows:
        k = key(z)
        require(k not in proposals)
        proposal(
            dict(z, arm="bank"), source(z)[z["s"]][0], float(specs[z["s"]]["tickSz"])
        )
        proposals[k] = z
        totals[k[:4]][0] += 1
    audited = {}
    for name in ("trades", "fixed"):
        for z in loadcsv(books / (name + ".csv")):
            k = key(z)
            feed = minute if "minute" in z["mode"] else source(z)
            tick = float(specs[z["s"]]["tickSz"])
            s = z["s"]
            execution(z, proposals[k], feed[s][0], tick)
            if name == "trades":
                totals[k[:4]][1] += 1
                audited[k] = z
            elif z == audited.get(k):
                continue
            else:
                inspect(
                    dict(z, arm="brake_bank"), specs[s], source(z)[s][0], feed[s], {}
                )
            peak(z, *feed[s])
            try:
                count = verify(z, feed[s], tick)
            except Exception as exc:
                print(k, z["locks"], z["start"], z["end"], flush=True)
                raise ValueError(k) from exc
            if name == "trades":
                totals[k[:4]][2] += count
    result = [
        {
            "pool": p,
            "window": w,
            "mode": m,
            "arm": k,
            "plans": a,
            "fills": b,
            "changes": c,
        }
        for (p, w, m, k), (a, b, c) in totals.items()
    ]
    export(dest / "audit.csv", result)
    print("plans, fills, locks", np.sum(list(totals.values()), axis=0))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
