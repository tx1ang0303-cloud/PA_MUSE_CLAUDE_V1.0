"""Independent price-action comparisons, pause clock reconstruction and data checks."""

import json
import math
from decimal import Decimal as D
from itertools import groupby
from pathlib import Path

import numpy as np

from archive import utc
from chain_bank import audit, build
from compare import loadcsv
from entry_rules import assess
from verify_minute import require


def check_vote(bars, hold, stamp):
    votes = []
    for s, b in bars.items():
        if hold[s]:
            continue
        j = b[:, 0].searchsorted(stamp)
        if j < 18 or j >= len(b) or b[j, 0] != stamp or min(b[j, 5], b[j - 4, 5]) <= 0:
            continue
        h = max(b[j - 18 : j, 2])
        l = min(b[j - 18 : j, 3])
        if h <= l:
            continue
        location = 2 * D(str(b[j, 4])) - D(str(h)) - D(str(l))
        votes.append(
            (location > 0, location < 0, b[j, 4] > b[j - 4, 4], b[j, 4] < b[j - 4, 4])
        )
    return [len(votes), *map(int, np.sum(votes, axis=0))] if votes else [0] * 5


def earlier(src, bank):
    all_rows = loadcsv(src / "all.csv")
    records = {r["key"]: r for r in all_rows}
    chosen = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    require(len(records) == len(all_rows))
    with np.load(src / "frames.npz") as z:
        panels = {k.split("_", 1)[1]: z[k] for k in z}
    hold = {v["symbol"]: int(v["reserved"]) for v in loadcsv(src / "catalog.csv")}
    require(set(hold) == set(panels))
    for c in loadcsv(src / "breadth.csv"):
        require(
            check_vote(panels, hold, int(c["stamp"]))
            == [
                int(c[n]) for n in ("count", "above", "below", "advancing", "declining")
            ]
        )
    for k, r in records.items():
        b = panels[r["symbol"]]
        j = b[:, 0].searchsorted(int(r["extreme_end"]))
        total = D(0)
        for n in range(j - 18, j + 1):
            hi, lo, prev = map(lambda x: D(str(x)), (b[n, 2], b[n, 3], b[n - 1, 4]))
            total += max(hi - lo, abs(hi - prev), abs(lo - prev))
        depth = abs(D(r["trough"]) - D(r["edge"]))
        d = int(r["side"])
        target, open_ = D(r["partial"]), D(r["entry"])
        commission = open_ * D(".0005") + (open_ * (1 + d * D(".0005")) + target) * D(
            ".0019"
        )
        keep = depth * 19 < 2 * total and d * (target - open_) >= 4 * commission
        require(keep == (k in chosen))
        if keep:
            require(all(chosen[k][field] == value for field, value in r.items()))
    require(set(chosen) <= set(records))
    build(src, bank)
    stats = audit(src, bank, all_signals=records)
    # Do not let the two off-clock funding slots affect the outcome.
    lo = utc("2022-12-18T16:00:00") // 1000
    hi = lo + 57600
    events = json.loads((bank / "events.json").read_text())
    require(
        not any(
            v["entry_time"] < hi and v["exit_end"] >= lo
            for m in events.values()
            for v in m.values()
        )
    )
    return stats


def evidence(src, plans, periods, specs):
    out = {}
    with np.load(src / "frames.npz") as f:
        frames = dict(f)
    for p in plans:
        bars = frames[periods[p.key] + "_" + p.symbol]
        b = bars[bars[:, 0] <= p.end]
        evidence = assess(p, b, int(specs[p.symbol]["listTime"]))
        j = int(np.flatnonzero(b[:, 0] == p.extreme_end)[0])
        x = [[D(str(a)) for a in row[1:5]] for row in b[j - 19 :]]
        if p.side == -1:
            x = [[-o, -l, -h, -c] for o, h, l, c in x]
        level = max(h for o, h, l, c in x[:19])
        two = strong = broken = 0
        for n, (o, h, l, c) in enumerate(x[20:], 20):
            t = int(b[j - 19 + n, 0])
            prev = x[n - 1]
            if n > 20 and c < o and prev[3] < prev[0] and c < prev[3]:
                two = two or t
            if c < o and c < prev[2] and 3 * c <= h + 2 * l:
                strong = strong or t
            if c <= level:
                broken = broken or t
        require(
            (evidence.two, evidence.strong, evidence.broken) == (two, strong, broken)
        )
        require(
            evidence.allow("seasoned")
            == (int(specs[p.symbol]["listTime"]) <= 1000 * (p.end - 2592000))
        )
        out[p.key] = evidence
    return out


def loss_groups(t):
    # Combine simultaneous cash outcomes independently of ordering and signal time.
    history = []
    run = until = 0
    for stamp, group in groupby(
        sorted(t, key=lambda r: int(r["exit_end"])), lambda r: int(r["exit_end"])
    ):
        v = list(group)
        value = math.fsum(float(e["net"]) for e in v)
        run = run + 1 if value < 0 else 0
        if run >= 2:
            until = stamp + 86400
        history.append(
            dict(time=stamp, count=len(v), net=value, streak=run, until=until)
        )
    return history


def check_pause(seq, decisions, trades, paused):
    history = loss_groups(trades)
    if paused is not None:
        last = seq[-1].end if seq else 0
        require(paused.history == [r for r in history if r["time"] <= last])
        actual = {v["key"] for v in paused.skipped}
        blocked = set()
        for r in history:
            if r["streak"] >= 2:
                blocked.update(
                    p.key for p in seq if r["time"] <= p.end < r["time"] + 86400
                )
        require(
            blocked == actual and not actual.intersection(r["key"] for r in decisions)
        )
    return history


if __name__ == "__main__":
    import sys

    src, bank = map(Path, sys.argv[1:])
    stats = earlier(src, bank)
    (bank / "audit.json").write_text(json.dumps(stats, indent=1))
    print(stats)
