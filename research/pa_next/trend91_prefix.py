"""Truncate every market to the decision time and re-derive the actual orders."""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from cluster89_post import Context
from compare import export, loadcsv
from swing87_more import strings
from tranche90_run import select
from trend70_data import START, day
from trend91_data import load
from trend91_signal import check, gap
from triangle88_signal import generate
from value75_panel import panel, rank
from verify_minute import require
from wave71_rank import midnight


def independent(a, t, d):
    j = int(a[:, 0].searchsorted(t))
    x = a[j - 16 : j]
    prev = 0
    for k in range(2, 16):
        left, mid, right = x[k - 2 : k + 1]
        if not (left[5] and mid[5] and right[5]):
            continue
        if abs(mid[4] - mid[1]) < (mid[2] - mid[3]) * 0.5 or (mid[4] - mid[1]) * d <= 0:
            continue
        if d > 0:
            ok = x[-1, 4] > left[2] and all(z[3] >= left[2] for z in x[k:] if z[5])
        else:
            ok = x[-1, 4] < left[3] and all(z[2] <= left[3] for z in x[k:] if z[5])
        if x[-1, 5] and ok:
            prev = int(right[0]) + 900
    return prev


def replay(parent, external, books, pool, source):
    data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    if pool == "transfer":
        data = load(external)
    rows = [
        r
        for r in loadcsv(books / "signals.csv")
        if r["pool"] == pool and r["window"] in ("full", "year")
    ]
    selected = [r for r in rows if r["source"] == source]
    stamps = sorted({int(r["t"]) for r in selected})
    require(len(stamps) >= 3)
    for r in selected:
        s, t, d = r["s"], int(r["t"]), int(r["side"])
        a = data[s][0]
        require(independent(a, t, d) == int(r["confirmed"]) == gap(a, t, d) <= t)
    counts = []
    for t in sorted({stamps[0], stamps[len(stamps) // 2], stamps[-1]}):
        short = {}
        for s, (a, f) in data.items():
            j = a[:, 0].searchsorted(t)
            if j:
                short[s] = a[:j], f[: f[:, 0].searchsorted(t)]
        require(max(a[-1, 0] for a, _ in short.values()) <= t - 900)
        lo = max(START if pool == "joint" else day("2021-02-01"), midnight(t) - 86400)
        ideas = generate(short, specs, rank(short, specs), lo, t + 1)
        plans = select(Context(), "full", ideas, lo, t + 1)["tandem"]
        actual = [
            strings(
                dict(
                    **asdict(p),
                    pool=pool,
                    window=rows[0]["window"],
                    confirmed=gap(short[p.s][0], p.t, p.side),
                )
            )
            for p in plans
            if p.t == t
        ]
        require(actual == [r for r in rows if int(r["t"]) == t])
        counts.append(
            {
                "pool": pool,
                "source": source,
                "t": t,
                "n": len(actual),
                "scope": len(short),
                "gap_checks": len(selected),
            }
        )
    return counts


def main(parent, external, books, dest):
    check()
    dest.mkdir()
    with ProcessPoolExecutor(max_workers=4) as jobs:
        tasks = [
            jobs.submit(replay, parent, external, books, pool, source)
            for pool, source in [
                ("joint", "parent"),
                ("joint", "break"),
                ("joint", "retest"),
                ("transfer", "parent"),
            ]
        ]
        rows = [r for task in tasks for r in task.result()]
    export(dest / "prefix.csv", rows)
    print("prefix", len(rows), sum(r["n"] for r in rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
