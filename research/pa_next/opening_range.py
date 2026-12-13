"""First excursion from the opening hour. System-only signals on completed bars."""

import hashlib
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import numpy as np

from allocation import SplitPlan, quality, split_rooms
from archive import utc
from recent_inputs import END
from structure import project
from verify_minute import require

START = utc("2024-09-01") // 1000
STUDIES = ("union", "width", "follow", "agreement", "continuation", "rejection")
MARKETS = ("crypto", "stock")


def calendar():
    """NY equity cash session as a shared clock, not OKX market hours."""
    closed = {
        "20240902",
        "20241128",
        "20241225",
        "20250101",
        "20250109",
        "20250120",
        "20250217",
        "20250418",
        "20250526",
        "20250619",
        "20250704",
        "20250901",
        "20251127",
        "20251225",
        "20260101",
        "20260119",
        "20260216",
        "20260403",
        "20260525",
        "20260619",
        "20260703",
        "20260907",
        "20261126",
    }
    short = {"20241129", "20241224", "20250703", "20251128", "20251224", "20261127"}
    day = datetime(2024, 8, 1, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    while day.timestamp() < END:
        md = day.strftime("%Y%m%d")
        if day.weekday() < 5 and md not in closed:
            start = int(day.timestamp())
            finish = start + (210 if md in short else 390) * 60
            if finish <= END:
                yield start, finish
        day += timedelta(days=1)


def accept(r, label):
    if label not in STUDIES:
        raise ValueError("unknown protocol")
    trend = r["family"] == "continuation"
    bysize = bool(int(r["small"])) == trend
    bybars = bool(int(r["strong"])) == trend
    return {
        "union": True,
        "width": bysize,
        "follow": bybars,
        "agreement": bysize and bybars,
        "continuation": trend,
        "rejection": not trend,
    }[label]


def plan(sym, market, tick, start, cut, bar, hi, lo, edge, d, trend, break_time):
    t = int(bar[0]) + 900
    upper, lower = (bar[2], bar[3]) if d > 0 else (bar[3], bar[2])
    enter = project(upper, tick, d > 0, d)
    stop = project(lower, tick, d < 0, -d)
    width = D(str(hi)) - D(str(lo))

    def aim(scale):
        return project(D(str(edge)) + d * width * scale, tick, d < 0)

    partial, final = aim(D("0.5")), aim(1)
    typ = ("H1" if d > 0 else "L1") if trend else "range_failure"
    k = f"pa1/{market}/{sym}/{t}/{typ}/{d}"
    p = SplitPlan(
        k,
        sym,
        market,
        typ,
        d,
        t,
        t + 900,
        enter,
        stop,
        final,
        cut if market == "stock" else None,
        t,
        start + 3600,
        break_time,
        t,
        partial,
        True,
    )
    if not quality(p):
        return None
    a, b = split_rooms(p, fee_bps=19)
    if a < D("0.5") or b < 1:
        return None
    return p


def examine(sym, market, tick, start, cut, raw, typical, rank, *, owner):
    """raw consists only of consecutive closed bars available at evaluation."""
    if (
        owner != "system"
        or market not in MARKETS
        or not np.isfinite([tick, typical]).all()
        or min(tick, typical) <= 0
        or type(rank) is not int
        or not 1 <= rank <= 24
        or cut <= start
    ):
        raise ValueError("unsafe range request")
    if len(raw) < 5:
        return "short", None
    early = raw[:4]
    if (
        not np.isfinite(early).all()
        or not np.array_equal(early[:, 0], np.arange(start, start + 3600, 900))
        or (early[:, 5] <= 0).any()
    ):
        return "inactive", None
    hi, lo = early[:, 2].max(), early[:, 3].min()
    if not hi > lo > 0:
        return "flat", None
    width = (hi - lo) / early[0, 1]
    outside = 0
    strong = prior = False
    finished = 0
    for i, row in enumerate(raw[4:16], 4):
        t, o, h, l, c, v = row
        end = int(t) + 900
        if end + 3600 > cut:
            break
        if t != start + i * 900 or not np.isfinite(row).all() or v <= 0:
            return "inactive", None
        high, low, unit = D(str(h)), D(str(l)), D(str(tick))
        up = high - D(str(hi)) >= unit
        down = D(str(lo)) - low >= unit
        if up and down:
            return "both", None
        if not outside:
            if not (up or down):
                continue
            outside = 1 if up else -1
            edge = hi if up else lo
            at = end
        a = outside
        firm = a * (c - edge) > 0
        side_of_midpoint = a * (2 * D(str(c)) - low - high)
        good = a * (c - o) > 0 and side_of_midpoint >= 0
        weak = a * (c - o) < 0 and side_of_midpoint <= 0
        held = finished and firm and good and (l <= edge if a > 0 else h >= edge)
        fail = a * (c - edge) < 0 and weak
        if held or fail:
            direction = a if held else -a
            p = plan(
                sym,
                market,
                tick,
                start,
                cut,
                row,
                hi,
                lo,
                edge,
                direction,
                bool(held),
                at,
            )
            if not p:
                return "space", None
            if (cut if market == "stock" else end + 72 * 3600) + 60 > END:
                return "censored", None
            return "eligible", dict(
                **asdict(p),
                period="range",
                reserved=0,
                coverage=1,
                session=start,
                rank=rank,
                edge=float(edge),
                origin=a,
                high=float(hi),
                low=float(lo),
                relative=float(width),
                normal=float(typical),
                small=int(width <= typical / 2),
                strong=int(strong),
                family="continuation" if held else "rejection",
                score=quality(p),
            )
        if firm:
            finished += 1
            if prior and good and a * (c - raw[i - 1, 4]) > 0:
                strong = True
        prior = firm and good
    return "untested" if outside else "inside", None


def scan(src):
    import json

    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("range46_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "9a863d16771cf951f5fdb1ef393e8fedbdb6a6d944908ed41d5fa7e0eb6e0b71"
    )
    meta = json.loads((src / "specs.json").read_text())
    with np.load(src / "sessions.npz") as z:
        bars = {s: z[s] for s in sorted(z.files)}
    require(set(meta) == set(bars))
    for s, m in bars.items():
        t, o, h, l, c, v = m.T
        require(
            np.isfinite(m).all()
            and np.all(np.diff(t) > 0)
            and np.all(t % 900 == 0)
            and np.all(
                (l > 0) & (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h) & (v >= 0)
            )
        )
    bank = {s: deque(maxlen=10) for s in bars}
    rows = []
    ranked = []
    stats = Counter()
    for start, end in calendar():
        cut = end - 900
        for market in MARKETS:
            leaders = sorted(
                (-sum(x[0] for x in hist), s)
                for s, hist in bank.items()
                if meta[s]["market"] == market and len(hist) == 10
            )
            if start < START:
                continue
            for rank, (negative, s) in enumerate(leaders[:24], 1):
                m = bars[s]
                quote = m[slice(*m[:, 0].searchsorted([start, cut]))]
                normal = median(x[1] for x in bank[s])
                reason, row = examine(
                    s,
                    market,
                    float(meta[s]["tickSz"]),
                    start,
                    cut,
                    quote,
                    normal,
                    rank,
                    owner="system",
                )
                ranked.append(
                    {
                        "session": start,
                        "market": market,
                        "symbol": s,
                        "rank": rank,
                        "prior": -negative,
                        "normal": normal,
                        "status": reason,
                    }
                )
                stats[market, reason] += 1
                if row:
                    rows.append(row)
        # Only completed sessions influence the next day's ranking.
        for s, m in bars.items():
            z = m[slice(*m[:, 0].searchsorted([start, end]))]
            if (
                len(z) * 900 != end - start
                or not len(z)
                or sum(z[:, 5]) <= 0
                or z[:, 2].max() <= z[:, 3].min()
            ):
                bank[s].clear()
            else:
                bank[s].append(
                    (
                        float(z[:, 5].sum()),
                        float((z[:, 2].max() - z[:, 3].min()) / z[0, 1]),
                    )
                )
    return sorted(rows, key=lambda r: (r["end"], r["symbol"])), ranked, stats
