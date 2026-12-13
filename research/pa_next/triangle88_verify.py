"""Audit triangle proposals using only 15m records through the order decision.
Only outcome() may inspect the following bars. It is not imported by the trader.
"""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from math import ceil, floor
from pathlib import Path

from compare import export, loadcsv
from early83_run import archives_for
from trend70_data import LAST, START, date
from triangle88_run import pairs
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_audit import close
from wave71_rank import FOUR, daily, midnight


def collapse(raw, d):
    result = []
    for block in raw.reshape(-1, 16, 6):
        if block[-1, 5] <= 0:
            return None
        rows = block[block[:, 5] > 0]
        result.append(
            (
                d * rows[0, 1],
                max(d * rows[:, 2 if d > 0 else 3]),
                min(d * rows[:, 3 if d > 0 else 2]),
                d * rows[-1, 4],
            )
        )
    return result


def reconstruct(bars):
    seq = []
    for j, (prev, r, nxt) in enumerate(zip(bars, bars[1:], bars[2:]), 1):
        a = prev[1] < r[1] > nxt[1]
        b = prev[2] > r[2] < nxt[2]
        if a and b:
            seq = []
        elif a:
            seq.append((1, j, r[1]))
        elif b:
            seq.append((-1, j, r[2]))
    return [
        max(g, key=lambda row: (row[2] * k, row[1]))
        for k, g in groupby(seq, key=lambda x: x[0])
    ][-5:]


def inspect(r, a, x, qual):
    d = int(r["side"])
    t, start = int(r["t"]), int(r["origin"])
    require(0 <= t - start <= 2 * FOUR and t % FOUR == start % FOUR == 0)
    i, j = a[:, 0].searchsorted([start - 19 * FOUR, t])
    raw = a[i:j]
    require(
        len(raw) == (t - start) // 900 + 304
        and raw[0, 0] == start - 19 * FOUR
        and raw[-1, 0] == t - 900
    )
    require(((raw[1:, 0] - raw[:-1, 0]) == 900).all())
    b = collapse(raw, d)
    req = reconstruct(b[:18])
    require(len(req) == 5 and r["pivot"] == ",".join(str(x[1]) for x in req))
    high = [q for q in req if q[0] == 1]
    low = [q for q in req if q[0] == -1]
    roof = high[-1][2]
    bot = low[-1][2]
    width = max(x[2] for x in high) - min(x[2] for x in low)
    require(max(x[2] for x in low) < min(x[2] for x in high))
    narrowing = (
        roof <= high[0][2]
        and bot >= low[0][2]
        and (roof != high[0][2] or bot != low[0][2])
    )
    require((r["narrow"] == "True") == narrowing and int(r["drive"]) == midnight(t))
    close(width, float(r["span"]))
    close(roof, d * float(r["level"]))
    require(all(row[3] <= roof for row in b[high[-1][1] : 18]))

    def up(row):
        return (
            row[3] > row[0] and row[3] >= 0.5 * (row[1] + row[2]) - abs(row[3]) * 5e-13
        )

    require(b[18][2] > bot and b[18][3] > roof and up(b[18]))
    if t != start:
        require(r["source"] == "retest" and r["kind"] == "TR")
        cross = False
        for k, row in enumerate(b[19:], 19):
            require(row[3] >= roof and row[2] > bot)
            cross = cross or row[2] <= roof
            require(bool(cross and row[3] > roof and up(row)) == (k == len(b) - 1))
    else:
        require(r["source"] == "break" and r["kind"] == "TB")
    step = float(x["tickSz"])
    e = round(d * (ceil(b[-1][1] / step - 1e-7) + 1) * step, 12)
    stop = round(
        d * (floor(min(z[2] for z in b[low[-1][1] :]) / step + 1e-7) - 1) * step, 12
    )
    require(min(e, stop) > 0 and d * (e - stop) >= 0.012 * e)
    close(e, float(r["entry"]))
    close(stop, float(r["stop"]))
    q = d * (roof + width)
    a0 = e * (1 + d * 0.0005)
    a1 = stop * (1 - d * 0.0005)
    reward = (d - 0.0019) * q - (d + 0.0019) * a0
    loss = (d + 0.0019) * a0 - (d - 0.0019) * a1
    close(reward / loss, float(r["netroom"]))
    for ts in (start, t):
        mom, k, liq, n = qual[r["s"], midnight(ts)]
        require(k <= n // 2 and d * mom > 0)
    require(k == int(r["rank"]) and n == int(r["count"]) and liq == int(r["liquidity"]))
    close(mom, float(r["momentum"]))
    close(
        1
        - (k - 1) / (n - 1)
        + abs(mom)
        + (b[-1][3] - b[-1][2]) / (b[-1][1] - b[-1][2]),
        float(r["score"]),
    )
    return d * bot, q


def outcome(r, a, end):
    t = int(r["t"])
    d = int(r["side"])
    if t + 2 * FOUR > end:
        return "censored"
    i, j = a[:, 0].searchsorted([t, t + 2 * FOUR])
    z = a[i:j]
    if len(z) != 32 or z[0, 0] != t or z[-1, 0] != t + 2 * FOUR - 900:
        return "gap"
    for bar in (15, 31):
        if z[bar, 5] <= 0:
            return "inactive"
        if d * (z[bar, 4] - float(r["level"])) < 0:
            return "inside1" if bar == 15 else "inside2"
    return "held"


def periods(parent, pool):
    if pool == "paired":
        for w, _, a, x, _, lo, hi, _ in pairs(parent):
            yield w, a, x, rank(a, x), lo, hi
        return
    a, x, r = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    yield "full", a, x, r, START, LAST
    for w, z, q, lo, hi in archives_for(parent, x, pool):
        yield w, z, x, q, lo, hi


def worker(job):
    parent, src, pool = job
    output = []
    by = defaultdict(list)
    for r in loadcsv(src / "signals.csv"):
        if r["pool"] == pool and r["source"] != "parent":
            by[r["window"]].append(r)
    if pool != "paired":
        for w in ("recent", "early", "later", "common"):
            items = by.pop(w, [])
            if items:
                require(
                    [dict(q, window="full") for q in items]
                    == [
                        q
                        for q in by["full"]
                        if int(items[0]["t"]) <= int(q["t"]) <= int(items[-1]["t"])
                    ]
                )
    for w, raw, specs, ranks, start, end in periods(parent, pool):
        qual = daily(raw, specs, ranks)
        for r in by.pop(w, []):
            a = raw[r["s"]][0]
            require(start <= int(r["t"]) < end)
            bot, target = inspect(r, a, specs[r["s"]], qual)
            output.append(
                dict(
                    **r,
                    day=date(int(r["t"])),
                    floor=bot,
                    projection=target,
                    next_two=outcome(r, a, end) if r["source"] == "break" else "na",
                )
            )
    require(not by)
    return output


def main(parent, src, dest):
    dest.mkdir()
    with ProcessPoolExecutor(4) as pool:
        rows = [
            r
            for part in pool.map(worker, [(parent, src, p) for p in (*POOLS, "paired")])
            for r in part
        ]
    export(dest / "patterns.csv", rows)
    print(len(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
