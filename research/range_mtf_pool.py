"""Fixed 8+8 research universe, matching the core pool in auto_trade_cycle.py.

Full contract IDs only. Ticks are versioned project settings, not a live venue
lookup. The pool is independent of trading switches, ranking and extra symbols.
"""
from decimal import Decimal, InvalidOperation
from math import isfinite


_STOCKS = ("SOXL", "TQQQ", "NVDA", "TSLA", "PLTR", "MSTR", "COIN", "QQQ")
_CRYPTO = {
    "ETH": "0.01", "LINK": "0.001", "BTC": "0.1", "SOL": "0.01",
    "XRP": "0.0001", "AVAX": "0.001", "DOGE": "0.00001", "BNB": "0.01",
}
POOL = {
    f"{base}-USDT-SWAP": {"asset_type": kind, "tick_size": tick}
    for kind, mapping in (("stock", dict.fromkeys(_STOCKS, "0.01")), ("crypto", _CRYPTO))
    for base, tick in mapping.items()
}
SYMBOLS = tuple(POOL)
STOCK_SYMBOLS = tuple(k for k in SYMBOLS if POOL[k]["asset_type"] == "stock")
CRYPTO_SYMBOLS = tuple(k for k in SYMBOLS if POOL[k]["asset_type"] == "crypto")


def instrument(symbol):
    if not isinstance(symbol, str) or symbol not in POOL:
        raise ValueError("unsupported_symbol")
    return POOL[symbol].copy()


def _positive_ratio(value):
    try:
        d = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid_tick") from exc
    if not d.is_finite() or d <= 0 or not (0 < float(d) and isfinite(float(d))):
        raise ValueError("invalid_tick")
    return d.as_integer_ratio()


def ticks(price, tick_size):
    """Exact integer tick count. Never round off-grid prices onto the grid."""
    p, q = _positive_ratio(price)
    a, b = _positive_ratio(tick_size)
    n, remainder = divmod(p * b, q * a)
    if remainder:
        raise ValueError("invalid_tick")
    return n


def price_from_ticks(n, tick_size):
    """Emit a numeric JSON price only if its decimal spelling preserves ticks."""
    if type(n) is not int or n <= 0:
        raise ValueError("invalid_tick")
    a, b = _positive_ratio(tick_size)
    try:
        price = (n * a) / b
    except OverflowError as exc:
        raise ValueError("unrepresentable_price") from exc
    if ticks(price, tick_size) != n:
        raise ValueError("unrepresentable_price")
    return price
