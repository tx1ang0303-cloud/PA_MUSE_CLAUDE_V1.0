"""Closed-bar swing structure and paper setups. All times are bar-end UTC seconds."""

import itertools
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import isfinite
from statistics import median

STEP = 900
WINDOW = 48


@dataclass(frozen=True, slots=True)
class Bar:
    end: int
    open: float
    high: float
    low: float
    close: float
    confirmed: bool

    def valid(self):
        return (
            type(self.end) is int
            and self.end > 0
            and self.end % STEP == 0
            and self.confirmed is True
            and all(
                positive(value)
                for value in (self.open, self.high, self.low, self.close)
            )
            and self.low
            <= min(self.open, self.close)
            <= max(self.open, self.close)
            <= self.high
        )


def positive(value):
    return type(value) in (int, float) and 0 < value <= 1e15 and isfinite(value)


@dataclass(frozen=True, slots=True)
class Pivot:
    side: int
    price: float
    end: int
    known: int


@dataclass(frozen=True, slots=True)
class Plan:
    key: str
    symbol: str
    market: str
    setup: str
    side: int
    end: int
    expiry: int
    entry: float
    stop: float
    target: float
    exit_by: int | None
    decision_time: int
    wave_start: int
    extreme_end: int
    known_at: int


def swings(bars):
    points = []
    for index in range(2, len(bars) - 2):
        pivot = bars[index]
        sides = (bars[index - 2], bars[index - 1], bars[index + 1], bars[index + 2])
        high = all(pivot.high > other.high for other in sides)
        low = all(pivot.low < other.low for other in sides)
        if high == low:
            continue
        point = Pivot(
            1 if high else -1,
            pivot.high if high else pivot.low,
            pivot.end,
            bars[index + 2].end,
        )
        if points and points[-1].side == point.side:
            if point.side * (point.price - points[-1].price) >= 0:
                points[-1] = point
        else:
            points.append(point)
    return points


def attempt(bars, side):
    """Number of the NEXT attempt if the next bar crosses the signal bar by one tick."""
    count, armed = 0, False
    for prior, bar in itertools.pairwise(bars):
        change = bar.high - prior.high if side == 1 else prior.low - bar.low
        if change < 0:
            armed = True
        elif change > 0 and armed:
            count += 1
            armed = False
    return count + 1 if armed else 0


def two_way(bars):
    overlap = changes = 0
    for prior, bar in itertools.pairwise(bars):
        shared = min(prior.high, bar.high) - max(prior.low, bar.low)
        spread = max(prior.high - prior.low, bar.high - bar.low)
        overlap += shared >= 0.5 * spread
        changes += abs(prior.close - bar.close)
    return (
        overlap >= 0.5 * (len(bars) - 1)
        and abs(bars[-1].close - bars[0].close) <= 0.3 * changes
    )


def strong(bar, side):
    span = bar.high - bar.low
    tail = bar.high - bar.close if side == 1 else bar.close - bar.low
    return span > 0 and side * (bar.close - bar.open) > 0 and tail <= span / 3


def project(value, tick, up, extra=0):
    grid = Decimal(str(tick))
    units = Decimal(str(value)) / grid
    rounding = ROUND_CEILING if up else ROUND_FLOOR
    return float((units.to_integral_value(rounding=rounding) + extra) * grid)


def plan(symbol, market, bar, tick, label, side, anchor, goal, exit_by, cost, context):
    edge = bar.high if side == 1 else bar.low
    entry = project(edge, tick, side == 1, side)
    stop = project(anchor, tick, side == -1, -side)
    target = project(goal, tick, side == -1)
    if (
        not all(positive(px) for px in (entry, stop, target))
        or side * (entry - stop) <= 0
        or side * (entry - edge) <= 0
        or side * (anchor - stop) <= 0
    ):
        return None, "invalid_structure"
    reward = side * (target - entry) - cost * (target + entry)
    loss = side * (entry - stop) + cost * (entry + stop)
    if reward < loss:
        return None, "no_room_after_cost"
    key = f"pa1/{market}/{symbol}/{bar.end}/{label}/{side}"
    return Plan(
        key,
        symbol,
        market,
        label,
        side,
        bar.end,
        bar.end + STEP,
        entry,
        stop,
        target,
        exit_by,
        bar.end,
        *context,
    ), "watch_trigger"


def reversal(bars, points):
    """Observe a break, retest and counterpush. No countertrend entry.

    Only use pivots that were confirmed before the structural break.
    A midpoint retrace is just an operational approximation to an extreme test.
    """
    if len(points) < 4:
        return None
    for i in range(len(points) - 1, 2, -1):
        earlier, base, defence, tip = points[i - 3 : i + 1]
        side = tip.side
        if (
            side * (tip.price - base.price) <= 0
            or side * (defence.price - earlier.price) <= 0
        ):
            continue
        stage = None
        midpoint = (tip.price + defence.price) / 2
        after = [bar for bar in bars if bar.end > tip.end]
        if len(after) > 12:
            break
        for bar in after:
            if side * (bar.close - tip.price) > 0:
                stage = None
                break
            if stage is None and side * (bar.close - defence.price) < 0:
                if bar.end <= tip.known or not strong(bar, -side):
                    break
                stage = "mtr_break"
            elif stage == "mtr_break" and side * (bar.close - midpoint) >= 0:
                stage = "mtr_retest"
            elif (
                stage == "mtr_retest"
                and strong(bar, -side)
                and side * (bar.close - defence.price) < 0
            ):
                stage = "mtr_second_push"
        if stage is not None:
            return stage
    return None


def opportunity(symbol, market, bars, tick, exit_by, cost, *, cadence=STEP):
    signal = bars[-1]
    prior = bars[-21:-1]
    ceiling = max(bar.high for bar in prior)
    base = min(bar.low for bar in prior)
    middle = (Decimal(str(ceiling)) + Decimal(str(base))) / 2
    if signal.high > ceiling and signal.low < base:
        return None, "outside_conflict"
    if two_way(prior):
        usual = median(bar.high - bar.low for bar in prior)
        if ceiling - base <= 3 * usual:
            return None, "tight_range"
        if signal.close > ceiling or signal.close < base:
            return None, "breakout_watch"
        for side, edge in ((1, base), (-1, ceiling)):
            extreme = signal.low if side == 1 else signal.high
            if (
                side * (extreme - edge) < 0
                and side * (signal.close - edge) > 0
                and strong(signal, side)
            ):
                return plan(
                    symbol,
                    market,
                    signal,
                    tick,
                    "range_failure",
                    side,
                    extreme,
                    middle,
                    exit_by,
                    cost,
                    (prior[0].end, signal.end, signal.end),
                )
        return None, "range_wait"
    points = swings(bars)
    stage = reversal(bars, points)
    if stage:
        return None, stage
    if len(points) < 4:
        return None, "unclear"
    peaks = [point for point in points if point.side == 1]
    troughs = [point for point in points if point.side == -1]
    highs = peaks[-1].price - peaks[-2].price
    lows = troughs[-1].price - troughs[-2].price
    if highs * lows <= 0:
        return None, "transition"
    side = 1 if highs > 0 else -1
    push = peaks[-1] if side == 1 else troughs[-1]
    defence = troughs[-1] if side == 1 else peaks[-1]
    if side * (signal.close - defence.price) < 0:
        return None, "reversal_watch"
    segment = [bar for bar in bars if bar.end >= push.end]
    if market == "stock" and any(
        right.end - left.end != cadence for left, right in itertools.pairwise(segment)
    ):
        return None, "overnight_reset"
    correction = segment[1:]
    if not correction:
        return None, "wait_pullback"
    if any(
        (bar.high > push.price if side == 1 else bar.low < push.price)
        for bar in correction
    ):
        return None, "new_extreme_wait"
    anchor = (
        min(bar.low for bar in correction)
        if side == 1
        else max(bar.high for bar in correction)
    )
    origin = next(
        (
            point
            for point in reversed(points)
            if point.side == -side and point.end < push.end
        ),
        None,
    )
    if origin is None or side * (anchor - origin.price) <= 0:
        return None, "reversal_watch"
    number = attempt(segment, side)
    if number == 0:
        return None, "wait_pullback"
    if number > 2:
        return None, "complex_pullback"
    if not strong(signal, side):
        return None, "weak_signal"
    if number == 1:
        drive = [bar for bar in bars if origin.end < bar.end <= push.end]
        if sum(strong(bar, side) for bar in drive) < 2 or two_way(drive):
            return None, "first_attempt_weak"
    label = ("H" if side == 1 else "L") + str(number)
    return plan(
        symbol,
        market,
        signal,
        tick,
        label,
        side,
        anchor,
        push.price,
        exit_by,
        cost,
        (origin.end, push.end, push.known),
    )


def calendar_valid(history, session, bars):
    if not isinstance(history, (list, tuple)) or not history:
        return False
    ends = []
    for pair in (*history, session):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(t) is not int or t <= 0 or t % STEP for t in pair)
        ):
            return False
        start, finish = pair
        if finish - start not in (12600, 23400) or (
            ends and start - ends[-1] < 16 * 3600
        ):
            return False
        ends.extend(range(start + STEP, min(finish, bars[-1].end) + 1, STEP))
    return [b.end for b in bars] == ends[-WINDOW:]


def evaluate(
    symbol, market, bars, tick, now, *, session=None, history=None, cost=0.0007
):
    if (
        not isinstance(symbol, str)
        or not symbol.isascii()
        or not symbol.isalnum()
        or symbol != symbol.upper()
        or market not in ("crypto", "stock")
        or not positive(tick)
        or tick < 1e-12
        or type(cost) not in (int, float)
        or not 0 <= cost < 0.05
    ):
        return None, "invalid_input"
    if (
        not isinstance(bars, (tuple, list))
        or len(bars) != WINDOW
        or not all(isinstance(bar, Bar) and bar.valid() for bar in bars)
    ):
        return None, "invalid_history"
    end = bars[-1].end
    if type(now) is not int or not end <= now < end + STEP:
        return None, "stale_or_future"
    exit_by = None
    if market == "stock":
        if not isinstance(session, (tuple, list)) or len(session) != 2:
            return None, "unknown_session"
        opening, close = session
        if (
            any(type(value) is not int or value % STEP for value in session)
            or close - opening not in (12600, 23400)
            or not opening < end <= now < close - 2 * STEP
        ):
            return None, "outside_session"
        if not calendar_valid(history, session, bars):
            return None, "incomplete_session"
        exit_by = close - STEP
    for left, right in itertools.pairwise(bars):
        gap = right.end - left.end
        if gap <= 0 or (gap != STEP and (market == "crypto" or gap < 16 * 3600)):
            return None, "discontinuous"
    return opportunity(symbol, market, bars, tick, exit_by, cost)
