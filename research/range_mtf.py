"""Per-contract reference prices at the close of a 5m candle. Research only.

The caller supplies finalized bars for one contract in ascending order, each a six-field
sequence (UTC open in ms, open, high, low, close, volume). Instrument identity,
source finality and actual observation time must be checked by the caller.
No bar opening at or after asof_ms may contribute.
"""
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

from .range_mtf_pool import instrument, price_from_ticks, ticks


FIVE = 300_000
FIFTEEN = 900_000


class _Bar(NamedTuple):
    open: int
    high: int
    low: int
    close: int
    traded: bool


def _number(value):
    try:
        d = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid_number") from exc
    if not d.is_finite() or d < 0:
        raise ValueError("invalid_number")
    return d


def _bar(raw, expected_ms, tick):
    if not isinstance(raw, (tuple, list)) or len(raw) != 6:
        raise ValueError("invalid_bar")
    if type(raw[0]) is not int or raw[0] != expected_ms:
        raise ValueError("invalid_time")
    o, h, l, c = (ticks(v, tick) for v in raw[1:5])
    if not l <= min(o, c) <= max(o, c) <= h:
        raise ValueError("invalid_ohlc")
    return _Bar(o, h, l, c, _number(raw[5]) > 0)


def _window(raw, end, step, count, tick):
    if raw is None:
        raise ValueError("missing")
    if not isinstance(raw, (tuple, list)) or len(raw) != count:
        raise ValueError("incomplete")
    return [_bar(r, end - (count - i) * step, tick) for i, r in enumerate(raw)]


def _trend(raw, t, tick):
    a, b, c = _window(raw, t // FIFTEEN * FIFTEEN, FIFTEEN, 3, tick)
    if not all(x.traded for x in (a, b, c)):
        raise ValueError("no_trades")
    if a.high < b.high < c.high and a.low < b.low < c.low:
        return "up"
    if a.high > b.high > c.high and a.low > b.low > c.low:
        return "down"
    return "neutral"


def _micro(raw, t, step, anchor, tick):
    bars = [r for r in _window(raw, t, step, FIVE // step, tick) if r.traded]
    if not bars:
        raise ValueError("no_trades")
    ohlc = (bars[0].open, max(r.high for r in bars),
            min(r.low for r in bars), bars[-1].close)
    if ohlc != anchor[:4]:
        raise ValueError("anchor_mismatch")
    return bars


def _counts(bars, edge, sign):
    """Independent, nonoverlapping touch/departure pairs for each definition."""
    closes = strict = 0
    pending_close = pending_strict = False
    for r in bars:
        extreme = r.low if sign == 1 else r.high
        touch = sign * (extreme - edge) <= 1
        away = sign * (r.close - edge) >= 3
        # A later bar can close away even if its wick touches the band.
        if pending_close and away:
            closes += 1
            pending_close = False
        elif touch:
            pending_close = True
        # The strict departure bar must stay outside the entire touch band.
        if touch:
            pending_strict = True
        elif pending_strict and away:
            strict += 1
            pending_strict = False
    return closes, strict


def observe_mtf(anchor, trend_bars, bars_15s=None, bars_1m=None, *, asof_ms, symbol):
    """One observation valid for [asof_ms, expires_ms). No intrabar repricing.

    asof_ms is exactly the anchor's close. Supply the most recent three closed
    15m bars and each available complete micro window within that anchor.
    The close rule was selected after SOXL case review and needs prospective
    testing per contract. Three ticks can be tiny relative to fees on crypto.
    The strict rule is a separate control. The trend only annotates direction.
    An unavailable micro window has null counts and flags, not failed tests.
    Invalid anchor or decision timestamp raises ValueError.
    """
    meta = instrument(symbol)
    tick = meta["tick_size"]
    t = asof_ms
    if type(t) is not int or not 10**12 <= t < 10**13 or t % FIVE:
        raise ValueError("invalid_asof_ms")
    a = _bar(anchor, t - FIVE, tick)
    if not a.traded:
        raise ValueError("no_anchor_trades")
    try:
        trend, status = _trend(trend_bars, t, tick), "ok"
    except ValueError as exc:
        trend, status = "unknown", str(exc)
    windows, statuses = {}, {}
    for tf, raw, step in (("15s", bars_15s, 15_000), ("1m", bars_1m, 60_000)):
        try:
            windows[tf] = _micro(raw, t, step, a, tick)
            statuses[tf] = "ok"
        except ValueError as exc:
            windows[tf] = None
            statuses[tf] = str(exc)
    sides = {}
    for side, edge, sign, opposite in (("long", a.low, 1, "down"),
                                       ("short", a.high, -1, "up")):
        dist = sign * (a.close - edge)
        row = dict(edge=price_from_ticks(edge, tick), quote=price_from_ticks(edge + sign, tick),
                   close_dist_ticks=dist, eligible_base=dist >= 3,
                   countertrend=None if trend == "unknown" else trend == opposite)
        for tf, bars in windows.items():
            counts = (None, None) if bars is None else _counts(bars, edge, sign)
            for rule, n in zip(("close", "strict"), counts):
                row[f"tests_{rule}_{tf}"] = n
                row[f"eligible_{rule}_{tf}"] = None if n is None else dist >= 3 and n >= 2
        sides[side] = row
    return dict(outcome="observe", symbol=symbol, **meta, anchor_ms=t - FIVE, asof_ms=t,
                expires_ms=t + FIVE, trend_15m=trend, trend_status=status,
                micro_status=statuses, sides=sides)
