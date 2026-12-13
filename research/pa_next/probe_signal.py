"""Evaluate two separate price-action questions on a closed signal bar only."""

from decimal import Decimal as D
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np

from verify_minute import require

FILTERS = ("breakout", "second", "both")


def protocol():
    file = Path(__file__).with_name("probe52_protocol.json")
    require(
        sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "f95debc9251764323bf7dc8107b068da179f269154b2106003680257e0f45d2f"
    )


def flag(signal, edge, side, stamp, *, owner):
    """Indices 0..14. Each event requires a later bar. No swaps of pivot pairs."""
    if (
        owner != "system"
        or type(side) is not int
        or side not in (1, -1)
        or type(stamp) is not int
        or stamp <= 900
        or stamp % 900
        or not isfinite(edge)
        or edge <= 0
        or signal.shape != (15, 6)
        or not np.isfinite(signal).all()
        or not np.array_equal(signal[:, 0], np.arange(stamp - 900, stamp, 60))
    ):
        raise ValueError("invalid closed signal")
    _, o, h, l, c, vol = signal.T
    if not np.all(
        (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (vol >= 0)
    ):
        raise ValueError("invalid prices")
    out = {
        "valid": int(vol.min() > 0),
        "touch": -1,
        "low": -1,
        "one": -1,
        "dip": -1,
        "two": -1,
        "break_at": -1,
        "prior": 0.0,
        "higher": 0,
        "held": 0,
        "breakout": 0,
        "second": 0,
        "both": 0,
    }
    if not out["valid"]:
        return out
    if side < 0:
        o, h, l, c, edge = -o, -l, -h, -c, -edge

    def seek(start, check):
        return next((i for i in range(start, 15) if check(i)), -1)

    touch = seek(0, lambda i: l[i] <= edge)
    out["touch"] = touch
    if touch < 0 or c[-1] <= edge:
        return out
    one = seek(touch + 1, lambda i: c[i] > o[i] and h[i] > h[i - 1])
    out["one"] = one
    if one < 0:
        return out
    low = touch + int(l[touch : one + 1].argmin())
    prior = max(h[max(0, low - 2) : low + 1])
    crossed = seek(low + 1, lambda i: c[i] > prior)
    br = int(crossed >= 0 and c[-1] > prior)
    dip = seek(one + 1, lambda i: l[i] < l[i - 1] and c[i] < c[i - 1])
    out.update(low=low, prior=side * prior, break_at=crossed, breakout=br, dip=dip)
    if dip < 0:
        return out
    two = seek(
        dip + 1,
        lambda i: (
            h[i] > h[i - 1]
            and c[i] > o[i]
            and 2 * D(str(c[i])) >= D(str(l[i])) + D(str(h[i]))
        ),
    )
    out["two"] = two
    if two < 0:
        return out
    higher = int(min(l[one + 1 : two + 1]) >= l[low])
    held = int(c[-1] > max(h[dip:two]))
    second = higher * held
    out.update(higher=higher, held=held, second=second, both=second * br)
    return out


def feature_rows(tape, db, positive):
    rows = []
    for k, p in db.plans.items():
        data, _ = tape.prices("range", p.symbol)
        raw = data[slice(*data[:, 0].searchsorted([p.end - 900, p.end]))]
        row = db.table[k]
        stats = flag(raw, float(row["edge"]), p.side, p.end, owner="system")
        rows.append(
            dict(
                key=k,
                stamp=p.end,
                symbol=p.symbol,
                market=p.market,
                side=p.side,
                family=row["family"],
                rank=int(row["rank"]),
                positive=int(k in positive),
                **stats,
            )
        )
    return rows
