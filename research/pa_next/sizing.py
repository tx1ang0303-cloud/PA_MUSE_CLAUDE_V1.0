"""Linear, quote-settled paper sizing only. All limits are supplied externally."""

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

from allocation import money, valid_book
from safety import positive


@dataclass(frozen=True)
class Size:
    units: Decimal
    first: Decimal
    remainder: Decimal
    stressed_loss: Decimal
    margin: Decimal


def size(
    s,
    entry,
    stop,
    side,
    unit_value,
    lot,
    minimum,
    margin_per_unit,
    trade_cap,
    fee_rate,
    gap_allowance,
    *,
    linear_verified=False,
):
    """Return None if two tradable pieces cannot fit the residual caps.
    gap_allowance is an assumed adverse price distance beyond the stop.
    Never guarantees the modelled loss is a maximum realized loss.
    """
    if (
        not valid_book(s)
        or len(s.slots) >= s.limit
        or linear_verified is not True
        or type(side) is not int
        or side not in (-1, 1)
        or not all(
            positive(v)
            for v in (
                entry,
                stop,
                unit_value,
                lot,
                minimum,
                margin_per_unit,
                trade_cap,
                fee_rate,
                gap_allowance,
            )
        )
        or fee_rate >= 1
    ):
        return None
    x, y, m, grid, least, collateral, cap, fee, slip = map(
        money,
        (
            entry,
            stop,
            unit_value,
            lot,
            minimum,
            margin_per_unit,
            trade_cap,
            fee_rate,
            gap_allowance,
        ),
    )
    adverse = y - side * slip
    if side * (x - y) <= 0 or adverse <= 0:
        return None
    loss = (side * (x - adverse) + (x + adverse) * fee) * m
    budget = min(cap, money(s.risk_cap) - sum(money(a.risk) for a in s.slots))
    usable = money(s.margin_cap) - sum(money(a.margin) for a in s.slots)
    increments = (min(budget / loss, usable / collateral) / grid).to_integral_value(
        rounding=ROUND_FLOOR
    )
    quantity = increments * grid
    first = (increments // 2) * grid
    rest = quantity - first
    if (
        min(first, rest) < least
        or quantity * loss > budget
        or quantity * collateral > usable
    ):
        return None
    return Size(quantity, first, rest, quantity * loss, quantity * collateral)
