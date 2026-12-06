"""SOXL pullback observations at 5m closes, independent of trading modules.

Input bars are (UTC open ms, open, high, low, close, volume), prices in
integer cents. Supplied history ends at the last completed candle for each
timeframe. The caller is responsible for symbol identity and finality.
This detector makes no session, fill, risk, or authorization decisions.
"""
import math

MODEL = "soxl_trend_pullback_v1"
SYMBOL = "SOXL-USDT-SWAP"
FIVE = 300_000
QUARTER = 900_000


def _window(rows, end, step, count):
    if not isinstance(rows, (tuple, list)) or len(rows) < count:
        return None
    latest = rows[-count:]
    for i, bar in enumerate(latest):
        if not isinstance(bar, (list, tuple)) or len(bar) != 6:
            return None
        t, o, h, l, c, volume = bar
        if type(t) is not int or t != end - (count-i)*step:
            return None
        if not all(type(x) is int for x in (o, h, l, c)):
            return None
        if not (0 < l <= min(o, c) <= max(o, c) <= h):
            return None
        try:
            if isinstance(volume, bool) or not math.isfinite(float(volume)) or float(volume) <= 0:
                return None
        except (TypeError, ValueError, OverflowError):
            return None
    return latest


def _hlc(bar, direction):
    _, _, high, low, close, _ = bar
    return (high, low, close) if direction == 1 else (-low, -high, -close)


def detect(five, fifteen, micro, *, asof_ms, confirm_seconds=60):
    """Return a research event or None. Required history lengths are 3, 20, 2."""
    if type(asof_ms) is not int or asof_ms <= 0 or asof_ms % FIVE:
        return None
    if type(confirm_seconds) is not int or confirm_seconds not in (15, 60):
        return None
    f = _window(five, asof_ms, FIVE, 3)
    q = _window(fifteen, asof_ms//QUARTER*QUARTER, QUARTER, 20)
    m = _window(micro, asof_ms, confirm_seconds*1000, 2)
    if f is None or q is None or m is None:
        return None
    if f[-1][4] != m[-1][4] or any(r[3] < f[-1][3] or r[2] > f[-1][2] for r in m):
        return None
    # Integer comparison avoids floating-point errors near equal means.
    delta = 4 * sum(r[4] for r in q[-5:]) - sum(r[4] for r in q)
    if not delta:
        return None
    direction = 1 if delta > 0 else -1
    high, low, close = _hlc(f[0], direction)
    _, test, retreat = _hlc(f[1], direction)
    recovery_high, recovery_low, reference = _hlc(f[2], direction)
    # Long: the pullback tests the former low, recovers, and closes below
    # the previous close. The next 5m must preserve the stop and target.
    if not (test <= low < retreat < close):
        return None
    stop, target = test - 1, high
    if recovery_low <= stop or recovery_high >= target:
        return None
    previous_high = _hlc(m[0], direction)[0]
    if reference <= max(retreat, previous_high):
        return None
    return dict(model=MODEL, symbol=SYMBOL, asof_ms=asof_ms,
                confirm_seconds=confirm_seconds, side="long" if direction == 1 else "short",
                reference_ticks=reference*direction, stop_ticks=stop*direction,
                target_ticks=target*direction, research_only=True)
