"""Pure admission check. A positive result is a risk ceiling, never an order."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR


@dataclass(frozen=True)
class Exposure:
    symbol: str
    risk: str
    owner: str
    status: str
    verified: bool


@dataclass(frozen=True)
class Account:
    equity: str
    day_open: str
    day_peak: str
    exposures: tuple[Exposure, ...]
    reconciled: bool
    stopped: bool


@dataclass(frozen=True)
class Candidate:
    symbol: str
    market: str
    eligible: bool
    cooldown: bool


@dataclass(frozen=True)
class Limits:
    slots: int = 5
    unit: str = "0.003"
    aggregate: str = "0.015"
    day_loss: str = "0.02"
    lock_start: str = "0.01"
    retention: str = "0.50"
    allow_stocks: bool = False


@dataclass(frozen=True)
class Result:
    reason: str
    ceiling: Decimal = Decimal(0)


def classify(opening_ids, strategy_ids, manual_ids, *, complete, previous=None):
    """Inputs are verified opening-order IDs scoped to the same position lifecycle."""
    if complete is not True or not opening_ids:
        return "unknown"
    for group in (opening_ids, strategy_ids, manual_ids):
        if not isinstance(group, (tuple, list, set, frozenset)) or any(
                not isinstance(value, str) or not value.strip() for value in group):
            return "unknown"
    opened = set(opening_ids)
    automatic = opened.intersection(strategy_ids)
    manual = opened.intersection(manual_ids)
    if automatic & manual or opened - (automatic | manual):
        return "unknown"
    if automatic and manual:
        return "mixed"
    owner = "system" if automatic else "manual"
    return owner if previous is None or previous == owner else "unknown"


def exit_scope(owner, action, *, verified, closes_only, target_owned):
    """Checks role boundaries, not execution approval. Never target the user's order."""
    if verified is not True or closes_only is not True or target_owned is not True:
        return False
    if owner == "manual":
        return action in ("PLAN_PLACE_SL", "PLAN_AMEND_SL")
    if owner == "system":
        return action in ("PLAN_PLACE_SL", "PLAN_AMEND_SL", "PLAN_TP", "PLAN_EXIT")
    return False


def bucket(symbol):
    for name, tickers in (
        ("semis", {"SOXL", "SOXS", "NVDA", "AMD", "AVGO", "MU", "INTC", "TSM", "ARM", "SMCI"}),
        ("nasdaq", {"QQQ", "TQQQ", "SQQQ"}),
        ("btc", {"BTC", "MSTR", "COIN"}),
    ):
        if symbol in tickers:
            return name
    return symbol


def amount(value):
    if not isinstance(value, str):
        raise ValueError("use decimal strings")
    number = Decimal(value)
    if not number.is_finite() or number < 0:
        raise ValueError("invalid account value")
    return number


def admit(account, candidate, limits=Limits()):
    if account.reconciled is not True or account.stopped is not False:
        return Result("account_blocked")
    if not isinstance(candidate.symbol, str) or not candidate.symbol.isalnum() or not candidate.symbol.isupper():
        return Result("invalid_symbol")
    if candidate.market not in ("crypto", "stock") or candidate.eligible is not True:
        return Result("not_eligible")
    if candidate.market == "stock" and limits.allow_stocks is not True:
        return Result("shadow_only")
    if candidate.cooldown is not False:
        return Result("cooldown")
    try:
        if type(limits.slots) is not int or limits.slots < 1:
            return Result("invalid_limits")
        unit, aggregate, loss, activation, retention = map(amount, (
            limits.unit, limits.aggregate, limits.day_loss, limits.lock_start, limits.retention))
        if not (0 < unit <= aggregate <= loss < 1 and 0 < activation < 1 and 0 < retention < 1):
            return Result("invalid_limits")
        equity, opening, peak = map(amount, (account.equity, account.day_open, account.day_peak))
        if min(equity, opening) <= 0 or peak < max(opening, equity):
            return Result("invalid_equity")
        used = Decimal(0)
        for item in account.exposures:
            if (item.owner not in ("manual", "system") or item.verified is not True
                    or item.status not in ("open", "pending") or not isinstance(item.symbol, str)
                    or not item.symbol.isalnum() or not item.symbol.isupper()):
                return Result("unknown_exposure")
            risk = amount(item.risk)
            if risk == 0:
                return Result("unknown_exposure")
            used += risk
            if bucket(item.symbol) == bucket(candidate.symbol):
                return Result("occupied_group")
        if len(account.exposures) >= limits.slots:
            return Result("slots_full")
        floor = opening * (1 - loss)
        if peak - opening >= opening * activation:
            floor = max(floor, opening + (peak - opening) * retention)
        base = min(opening, equity)
        space = min(base * unit, base * aggregate - used, equity - floor - used)
        if space <= 0:
            return Result("no_headroom")
        ceiling = space.quantize(Decimal("0.0001"), rounding=ROUND_FLOOR)
        return Result("within_budget", ceiling) if ceiling > 0 else Result("no_headroom")
    except (ArithmeticError, TypeError, ValueError, AttributeError):
        return Result("invalid_input")

