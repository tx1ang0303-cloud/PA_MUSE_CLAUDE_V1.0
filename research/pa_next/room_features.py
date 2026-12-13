"""Only a causally sliced tape and a known PA plan reach the intraday classifier."""

from decimal import Decimal as D
from statistics import median

import numpy as np

from exits import grid
from minute import unit

FEATURES = (
    "cover_rate",
    "first_rate",
    "required",
    "body",
    "location",
    "cost_ratio",
    "drive",
    "swing",
    "trend",
    "side",
    "stock",
)
RULES = ("room", "range", "push", "room_push", "range_push", "positive", "quintile")
PAIRED = ("room", "positive", "quintile")
STYLES = ("union", *(k + "_free" for k in RULES), *PAIRED)


def check_rows(tape, start, end):
    n = (end - start) // 60
    if (
        len(tape) == 0
        or tape.shape[1:] != (6,)
        or n % len(tape)
        or not np.array_equal(tape[:, 0], np.arange(start, end, n // len(tape) * 60))
        or not np.isfinite(tape).all()
    ):
        raise ValueError("incomplete bar clock")
    _, o, h, l, c, v = tape.T
    if not np.all(
        (l > 0) & (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h) & (v >= 0)
    ):
        raise ValueError("invalid quotation")


def projection(p, tick):
    d = p.side
    entry = D(str(grid(p.entry * (1 + d * 0.0005), tick, -d)))
    cost = D(".0019")
    slip = D(".0005") * D(str(p.entry))
    flat = (entry * (1 + d * cost) + d * slip) / (1 - d * cost)
    # No future funding credits used in the price screen.
    return entry, flat


def analog(p, tick, day, pos, remaining):
    """Full past session, starting at the same offset. Never include a future session."""
    part = day[pos : min(pos + remaining, len(day) - 1)]
    if len(part) < 4 or np.any(day[:, 5] <= 0):
        return None
    entry, flat = projection(p, tick)
    pivot = D(str(part[0, 1]))
    d = p.side
    stop = D(str(p.stop)) * pivot
    profit = D(str(p.partial)) * pivot
    threshold = flat * pivot
    covered = first = 0
    for _, _, h, l, _, _ in part:
        fav, adv = (h, l) if d == 1 else (l, h)
        if d * (D(str(adv)) * entry - stop) <= 0:
            break
        z = D(str(fav)) * entry
        if d * (z - threshold) >= 0:
            covered = 1
        if d * (z - profit) >= 0:
            first = 1
            break
    return covered, first, float((day[:, 2].max() - day[:, 3].min()) / day[0, 1])


def describe(p, tick, start, end, prior, today, minutes, *, owner):
    from allocation import quality

    if (
        owner != "system"
        or tick <= 0
        or not np.isfinite(tick)
        or start % 900
        or end % 900
        or p.end % 900
        or not p.gate
        or not quality(p)
        or end - p.end < 4500
        or p.end - start < 4500
        or len(prior) > 20
    ):
        raise ValueError("not a closed system plan")
    pos = (p.end - start) // 900
    if len(today) != pos or len(minutes) != 15:
        raise ValueError("unexpected signal length")
    check_rows(today, start, p.end)
    check_rows(minutes, p.end - 900, p.end)
    if np.min(today[:, 5]) <= 0:
        raise ValueError("inactive context")
    d = p.side
    _, o, h, l, c, _ = today[-1]
    live = minutes[minutes[:, 5] > 0]
    if (
        not len(live)
        or h <= l
        or not np.allclose(
            [o, h, l, c],
            [live[0, 1], max(live[:, 2]), min(live[:, 3]), live[-1, 4]],
            rtol=1e-10,
            atol=1e-12,
        )
    ):
        raise ValueError("inconsistent candle")
    xs = []
    last = 0
    for a, b, m in prior:
        if (
            a < last
            or b > start
            or a >= b
            or b - a not in (12600, 23400)
            or a % 900
            or len(m) != (b - a) // 900
        ):
            raise ValueError("history crosses signal day")
        check_rows(m, a, b)
        last = b
        z = analog(p, tick, m, pos, (end - p.end) // 900 - 1)
        if z:
            xs.append(z)
    n = len(xs)
    cover = sum(v[0] for v in xs)
    target = sum(v[1] for v in xs)
    typical = median(v[2] for v in xs) if n else 0.0
    desired = float(
        (max(p.partial, today[:, 2].max()) - min(p.partial, today[:, 3].min()))
        / today[0, 1]
    )
    lo, hi, close = (D(str(z)) for z in (l, h, c))
    distance = close - lo if d > 0 else hi - close
    blocks = [b[b[:, 5] > 0] for b in (minutes[5:10], minutes[10:])]
    drive = int(
        all(len(b) and d * (b[-1, 4] - b[0, 1]) > 0 for b in blocks)
        and d * (blocks[1][-1, 4] - blocks[0][-1, 4]) > 0
    )
    push = int(drive and distance * 4 >= 3 * (hi - lo))
    room = int(n >= 15 and 3 * cover >= 2 * n and 3 * target >= n)
    broad = int(n >= 15 and desired <= typical)
    return {
        "key": p.key,
        "stamp": p.end,
        "market": p.market,
        "symbol": p.symbol,
        "history_end": last,
        "n": n,
        "cover": cover,
        "hits": target,
        "typical": typical,
        "desired": desired,
        "cover_rate": cover / n if n else 0.0,
        "first_rate": target / n if n else 0.0,
        "required": desired / typical if typical else 0.0,
        "body": float(d * (c - o) / (h - l)),
        "location": float(distance / (hi - lo)),
        "cost_ratio": 0.0014 * (p.entry + p.partial) / unit(p),
        "drive": drive,
        "swing": float(
            d * (c - today[-5, 1]) / (today[-5:, 2].max() - today[-5:, 3].min())
        ),
        "trend": int(p.setup != "range_failure"),
        "side": d,
        "stock": int(p.market == "stock"),
        "room": room,
        "range": broad,
        "push": push,
        "room_push": room * push,
        "range_push": broad * push,
    }


def extract(src, tape, db, *, dates=None):
    from opening_range import calendar

    dates = list(calendar()) if dates is None else list(dates)
    lookup = {t: i for i, (t, _) in enumerate(dates)}
    with np.load(src / "sessions.npz") as z:
        bars = dict(z)
    rows = []
    for k, p in db.plans.items():
        start = int(db.table[k]["session"])
        i = lookup[start]
        a = bars[p.symbol]
        prior = []
        for x, y in dates[max(i - 20, 0) : i]:
            m = a[slice(*a[:, 0].searchsorted([x, y]))]
            if len(m) * 900 == y - x:
                prior.append((x, y, m))
        today = a[slice(*a[:, 0].searchsorted([start, p.end]))]
        m, _ = tape.prices("range", p.symbol)
        minutes = m[slice(*m[:, 0].searchsorted([p.end - 900, p.end]))]
        r = describe(
            p,
            float(tape.meta[p.symbol]["tickSz"]),
            start,
            dates[i][1],
            prior,
            today,
            minutes,
            owner="system",
        )
        r.update(rank=int(db.table[k]["rank"]), family=db.table[k]["family"])
        rows.append(r)
    return rows


def selected(r, label):
    if label not in STYLES:
        raise ValueError("unknown admission rule")
    return label == "union" or bool(int(r[label.removesuffix("_free")]))
