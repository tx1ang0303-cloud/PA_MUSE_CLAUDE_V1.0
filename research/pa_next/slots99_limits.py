"""Ex post price allowances on fixed joint proposals, with local boundaries and no carry-in."""

import sys
from calendar import monthrange
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from slots99_book import check
from trend70_data import LAST, RECENT, START, date
from value75_panel import panel
from verify_minute import require
from wave71_audit import close

DAY = 86400
STEP = 900
LEGACY = {"parent", "break", "retest"}


def periods(lo, hi):
    for d in range(lo, hi - 30 * DAY + 1, DAY):
        yield "rolling", d, d + 30 * DAY
    while lo < hi:
        year, mon, dd = map(int, date(lo).split("-"))
        nxt = lo + (monthrange(year, mon)[1] - dd + 1) * DAY
        if dd == 1 and nxt <= hi:
            yield "calendar", lo, nxt
        lo = nxt


def allowance(r, data, hi):
    start = int(r["start"])
    if not start or start >= hi:
        return 0.0, 0, 0
    tape, rates = data[r["s"]]
    # First tradable bar ending at/after 72 hours, truncated to the requested period.
    a = tape[np.searchsorted(tape[:, 0], start) : np.searchsorted(tape[:, 0], hi)]
    ends = np.flatnonzero((a[:, 0] + STEP >= start + 3 * DAY) & (a[:, 5] > 0))
    if ends.size:
        a = a[: int(ends[0]) + 1]
        hi = int(a[-1, 0]) + STEP
    missing = (hi - start) // STEP - len(a)
    valid = a[a[:, 5] > 0]
    require(missing >= 0 and len(valid) and valid[0, 0] == start)
    d = int(r["side"])
    entry = float(r["fill"])
    size = float(r["u"])
    top = float(valid[:, 2].max())
    gain = top - entry if d == 1 else entry - float(valid[:, 3].min())
    rates = rates[
        rates[:, 0].searchsorted(start, side="right") : rates[:, 0].searchsorted(hi)
    ]
    carry = sum(abs(float(x)) * top for t, x in rates if start < t < hi and d * x < 0)
    return max(0.0, gain + carry) * size, hi, missing


def summarize(rows, group, lo, hi, data):
    fixed = [r for r in rows if lo <= int(r["t"]) < hi]
    for scope in ("original", "expanded"):
        sel = [r for r in fixed if scope == "expanded" or r["source"] in LEGACY]
        hits = [r for r in sel if 0 < int(r["start"]) < hi]
        vals = [allowance(r, data, hi) for r in hits]
        budget = sum(r["state"] == "budget" for r in sel)
        total = sum(x for x, _, _ in vals)
        out = {
            "window": group,
            "scope": scope,
            "from": date(lo),
            "through": date(hi - DAY),
            "days": (hi - lo) // DAY,
            "signals": len(sel),
            "budget": budget,
            "fills": len(hits),
            "missing": sum(x for _, _, x in vals),
            "allowance": total,
            "pct": total / 5,
            "reaches_100": int(total >= 100),
        }
        if group in ("full", "recent"):
            for r, (v, stop, _) in zip(hits, vals, strict=True):
                require(stop == int(r["until"]))
                close(v, float(r["envelope"]))
            out.update(
                positive_sum=sum(max(0.0, float(r["net"])) for r in hits),
                net_sum=sum(float(r["net"]) for r in hits),
            )
        yield out


def main(parent, books, dest):
    check()
    data, _, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    rows = [
        r
        for r in loadcsv(books / "isolated.csv")
        if r["pool"] == "joint" and r["mode"] == "base"
    ]
    res = []
    for group, lo in (("recent", RECENT), ("full", START)):
        part = [r for r in rows if r["window"] == group]
        res.extend(summarize(part, group, lo, LAST, data))
    rolling = [
        r for w, a, b in periods(START, LAST) for r in summarize(part, w, a, b, data)
    ]
    require(len(rolling) == 2 * (650 + 22) and len(res) == 4)
    dest.mkdir()
    export(dest / "calendar.csv", rolling)
    export(dest / "bounds.csv", res)
    print(len(rolling), len(res), sum(r["missing"] for r in res))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
