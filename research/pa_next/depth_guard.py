"""Offline only. Bound an existing opening reservation at an observed trigger."""

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

from allocation import quality
from depth_pricing import sweep, validate
from exits import grid


@dataclass(frozen=True)
class Budget:
    key: str
    qty: float
    risk: float
    margin: float
    owner: str = "system"
    role: str = "open"
    filled: float = 0.0
    verified: bool = False


@dataclass(frozen=True)
class Quote:
    qty: float
    price: float
    margin: float
    risk: float
    stop_test: float


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def inspect(p, b, spec, book, at, trigger, *, owner):
    """Only reduce a previously accepted reservation. Missing evidence is ineligible."""
    if (
        not isinstance(b, Budget)
        or owner != "system"
        or b.owner != "system"
        or b.role != "open"
        or b.verified is not True
        or type(b.filled) not in (float, int)
        or b.filled != 0
    ):
        return None
    if (
        not quality(p)
        or b.key != p.key
        or not all(positive(x) for x in (b.qty, b.risk, b.margin))
    ):
        return None
    if (
        type(at) is not int
        or type(trigger) is not int
        or not p.end * 1000 <= trigger <= at < p.expiry * 1000
        or at - trigger > 1000
    ):
        return None
    try:
        if (
            not isinstance(book, dict)
            or book.get("symbol") != p.symbol
            or book.get("at") != at
            or not 0 < at - book["last"] <= 1000
        ):
            return None
        validate(book)
        tick, ct, step, minimum = [
            float(spec[k]) for k in ("tickSz", "ctVal", "lotSz", "minSz")
        ]
        if not all(positive(x) for x in (tick, ct, step, minimum)):
            return None
        for side in ("bids", "asks"):
            if not all(positive(px) and positive(q) for px, q in book[side]):
                return None
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        return None
    d = p.side
    collar = grid(p.entry * (1 + d * 0.0005), tick, -d)
    side = book["asks" if d == 1 else "bids"]
    room = sum(Decimal(str(q)) for px, q in side if d * (px - collar) <= 0)
    unit = Decimal(str(step)) * 2
    hi = int(
        (min(Decimal(str(b.qty)), room) / unit).to_integral_value(rounding=ROUND_FLOOR)
    )
    if not hi:
        return None

    # Worst permitted opening price plus adverse liquidation at the original stop.
    # The entry book provides an observable spread/impact proxy, not a future bid.
    def test(n):
        q = float(unit * n)
        price = sweep(book, d, q, collar)
        size = unit * n
        pending = size
        paid = Decimal(0)
        for px, lots in book["bids" if d == 1 else "asks"]:
            take = min(Decimal(str(lots)), pending)
            paid += Decimal(str(px)) * take
            pending -= take
            if not pending:
                break
        if price is None or pending:
            return None
        # Stay in quantity-weighted price units until rounding to the tick grid.
        cap = Decimal(str(collar))
        start = Decimal(str(p.entry))
        spacing = Decimal(str(tick))
        allowance = max(Decimal("0.001") * start * size, 2 * d * (cap * size - paid))
        ticks = (
            (d * Decimal(str(p.stop)) * size - allowance) / (size * spacing)
        ).to_integral_value(rounding=ROUND_FLOOR)
        mark = d * ticks * spacing
        face = size * Decimal(str(ct))
        adverse = float(mark)
        cash = float(face * (d * (cap - mark) + Decimal("0.0014") * (cap + mark)))
        margin = float(face * max(start * Decimal("1.001"), Decimal(str(side[0][0]))))
        if (
            not all(positive(v) for v in (price, adverse, cash, margin))
            or cash > b.risk
            or margin > b.margin
        ):
            return None
        return Quote(q, price, margin, cash, adverse)

    lo = 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        result = test(mid)
        if result is None:
            hi = mid - 1
        else:
            lo = mid + 1
            best = result
    return best if best and best.qty / 2 >= minimum else None
