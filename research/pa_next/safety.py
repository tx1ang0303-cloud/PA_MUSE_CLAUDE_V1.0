"""Local-only ownership, stop proposals and reservation accounting. No transport."""

from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import isfinite


def positive(value):
    return type(value) in (float, int) and 0 < value <= 1e15 and isfinite(value)


def valid_symbol(value):
    return (
        isinstance(value, str)
        and value.isascii()
        and value.isalnum()
        and value == value.upper()
    )


@dataclass(frozen=True)
class Manual:
    identity: tuple
    owner: str
    side: int
    units: float
    quote: float
    basis: float
    tick: float
    initial: float
    tightest: float | None = None
    source: str = "missing"
    order_price: float | None = None
    order_units: float | None = None
    complete: bool = False
    pending: bool = False


def manual(snapshot, keep=0.50):
    """Proposals only. Never return a profit target, cancel or discretionary close."""
    hold = ("review", None, None)
    if (
        not isinstance(snapshot, Manual)
        or type(snapshot.side) is not int
        or snapshot.owner != "manual"
        or snapshot.complete is not True
        or snapshot.pending is not False
        or snapshot.side not in (-1, 1)
        or not isinstance(snapshot.identity, tuple)
        or len(snapshot.identity) != 5
        or not all(
            isinstance(value, str) and value.strip() for value in snapshot.identity
        )
        or snapshot.identity[3] != ("long" if snapshot.side == 1 else "short")
        or snapshot.identity[2] not in ("isolated", "cross")
        or not positive(keep)
        or keep >= 1
        or snapshot.source not in ("missing", "guard", "user")
    ):
        return hold
    if not all(
        positive(value)
        for value in (
            snapshot.units,
            snapshot.quote,
            snapshot.basis,
            snapshot.tick,
            snapshot.initial,
        )
    ):
        return hold
    if (
        snapshot.tick < 1e-12
        or snapshot.side * (snapshot.initial - snapshot.basis) >= 0
    ):
        return hold
    if snapshot.source == "missing":
        if any(
            value is not None
            for value in (snapshot.order_price, snapshot.order_units, snapshot.tightest)
        ):
            return hold
    elif not positive(snapshot.order_units) or not positive(snapshot.order_price):
        return hold
    side = snapshot.side
    tick = Decimal(str(snapshot.tick))
    quote, basis, anchor = (
        Decimal(str(value))
        for value in (snapshot.quote, snapshot.basis, snapshot.initial)
    )
    if anchor % tick:
        return hold
    for value in (snapshot.tightest, snapshot.order_price):
        if value is not None:
            if not positive(value) or Decimal(str(value)) % tick:
                return hold
            if side * (Decimal(str(value)) - anchor) > 0:
                anchor = Decimal(str(value))
    if side * (quote - anchor) < tick:
        return hold
    if side * (quote - basis) > 0:
        candidate = basis + Decimal(str(keep)) * (quote - basis)
        rounding = ROUND_CEILING if side == 1 else ROUND_FLOOR
        candidate = (candidate / tick).to_integral_value(rounding=rounding) * tick
        if side * (candidate - anchor) > 0 and side * (quote - candidate) >= tick:
            anchor = candidate
    if snapshot.source == "user":
        if snapshot.order_units != snapshot.units or snapshot.order_price != float(
            anchor
        ):
            return hold
        return "hold", None, None
    if (
        snapshot.source == "guard"
        and snapshot.order_price == float(anchor)
        and snapshot.order_units == snapshot.units
    ):
        return "hold", None, None
    action = (
        "model_tighten_or_resize" if snapshot.source == "guard" else "model_initial"
    )
    return action, float(anchor), snapshot.units


@dataclass(frozen=True)
class Intent:
    key: str
    instrument: str
    direction: int
    total: float
    risk: float
    filled: float = 0
    state: str = "reserved"
    exchange_id: str = ""

    @property
    def outstanding(self):
        return (
            0
            if self.state in ("cancelled", "rejected", "filled")
            else self.risk * (1 - self.filled / self.total)
        )

    @property
    def position_risk(self):
        return self.risk * self.filled / self.total


def valid_intent(order):
    if not (
        isinstance(order, Intent)
        and isinstance(order.key, str)
        and order.key.strip()
        and valid_symbol(order.instrument)
        and type(order.direction) is int
        and order.direction in (-1, 1)
        and positive(order.total)
        and positive(order.risk)
        and type(order.filled) in (float, int)
        and 0 <= order.filled <= order.total
    ):
        return False
    if order.state == "reserved":
        return order.filled == 0 and order.exchange_id == ""
    if not isinstance(order.exchange_id, str) or not order.exchange_id.strip():
        return False
    return {
        "accepted": order.filled == 0,
        "partial": 0 < order.filled < order.total,
        "filled": order.filled == order.total,
        "cancelled": order.filled < order.total,
        "rejected": order.filled == 0,
    }.get(order.state, False)


def receipt(order, key, instrument, direction, exchange_id, state, cumulative):
    """One verified child order per intent. Unknown or partial outcomes keep their exposure."""
    if (
        not valid_intent(order)
        or type(direction) is not int
        or key != order.key
        or instrument != order.instrument
        or direction != order.direction
        or not isinstance(exchange_id, str)
        or not exchange_id.strip()
        or order.exchange_id
        and exchange_id != order.exchange_id
        or type(cumulative) not in (int, float)
        or not isfinite(cumulative)
        or not order.filled <= cumulative <= order.total
    ):
        raise ValueError("unmatched receipt")
    if order.state in ("cancelled", "rejected", "filled"):
        if state != order.state or cumulative != order.filled:
            raise ValueError("terminal conflict")
        return order
    valid = {
        "accepted": cumulative == 0,
        "partial": 0 < cumulative < order.total,
        "filled": cumulative == order.total,
        "cancelled": cumulative < order.total,
        "rejected": cumulative == 0 and order.state == "reserved",
    }
    if valid.get(state) is not True:
        raise ValueError("unknown state or inconsistent fill")
    return replace(order, filled=cumulative, state=state, exchange_id=exchange_id)


def exposure(market, symbol, side):
    """Broad directional proxy for the paper queue, never an execution side."""
    if (
        type(side) is not int
        or side not in (-1, 1)
        or market not in ("stock", "crypto")
    ):
        raise ValueError("invalid exposure")
    if market == "stock":
        if symbol in ("SQQQ", "SOXS"):
            return market, -side
        if symbol in ("UVXY", "TMF", "USO"):
            return "other", side
    return market, side


def group(symbol):
    for key, members in (
        (
            "semis",
            {
                "SOXL",
                "SOXS",
                "NVDA",
                "AMD",
                "AVGO",
                "MU",
                "TSM",
                "ARM",
                "INTC",
                "AMAT",
                "MRVL",
                "QCOM",
                "SNDK",
                "WDC",
                "ASML",
                "CRDO",
                "ALAB",
                "TER",
                "AXTI",
                "KLAC",
                "LRCX",
                "ON",
            },
        ),
        ("optical", {"AAOI", "COHR", "LITE", "CIEN", "POET"}),
        ("compute", {"CRWV", "NBIS", "APLD", "IREN"}),
        ("space", {"LUNR", "RDW", "ASTS", "RKLB"}),
        ("ETH", {"ETH", "BMNR"}),
        ("nasdaq", {"QQQ", "SQQQ", "TQQQ"}),
        ("bitcoin", {"BTC", "MSTR", "COIN"}),
    ):
        if symbol in members:
            return key
    return symbol


def handoff(facts):
    checks = (
        "old_release_verified",
        "single_writer",
        "positions_matched",
        "orders_matched",
        "pending_resolved",
        "protection_verified",
        "budget_matched",
        "daily_lock_preserved",
    )
    return tuple(name for name in checks if facts.get(name) is not True)


def capacity(rows, candidate, budget, *, complete, blocked):
    """Only accepts already consolidated exposure tuples (symbol, risk, verified)."""
    if complete is not True or blocked is not False or not positive(budget):
        return False
    if (
        not isinstance(rows, (list, tuple))
        or not valid_intent(candidate)
        or candidate.state != "reserved"
    ):
        return False
    if len(rows) >= 5:
        return False
    used = Decimal(0)
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return False
        symbol, risk, verified = row
        if verified is not True or not valid_symbol(symbol) or not positive(risk):
            return False
        if group(symbol) == group(candidate.instrument):
            return False
        used += Decimal(str(risk))
    return used + Decimal(str(candidate.risk)) <= Decimal(str(budget))
