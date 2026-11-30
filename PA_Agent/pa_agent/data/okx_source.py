"""OKX public candles data source (market data needs no API key).

Replaces yfinance for SOXL: OKX perpetual SOXL-USDT-SWAP candles are
real-time (no ~15 min Yahoo delay), trade 24/7, and are the exact
instrument the execution layer trades, so PA entry/SL/TP line up with
the live price instead of the US-session close.

Data comes from the OKX CLI (`okx market candles --json`), which already
works on this VM through its proxy; direct REST from the VM is blocked
by Cloudflare (HTTP 403 error 1010), so do not switch this to urllib.

OKX candle row (newest-first): [ts_ms, o, h, l, c, vol, volCcy,
volCcyQuote, confirm]; confirm "0" = forming bar, "1" = closed.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess

from pa_agent.data.base import (
    DataSource,
    DataSourceTransientError,
    KlineBar,
    normalize_kline_bar,
)

logger = logging.getLogger(__name__)

# PA timeframe -> OKX bar string
_TF_MAP: dict[str, str] = {
    "1m": "1m",
    "2m": "2m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1H",
    "4h": "4H",
    "1d": "1D",
    "1w": "1W",
    "1M": "1M",
}

# PA symbol -> OKX instrument
_INST_MAP: dict[str, str] = {
    "SOXL": "SOXL-USDT-SWAP",
    "SOXL-USDT-SWAP": "SOXL-USDT-SWAP",
    "SOXL-USDT": "SOXL-USDT-SWAP",
    "BTC": "BTC-USDT-SWAP",
    "BTC-USDT-SWAP": "BTC-USDT-SWAP",
    "SOL": "SOL-USDT-SWAP",
    "SOL-USDT-SWAP": "SOL-USDT-SWAP",
    "ETH": "ETH-USDT-SWAP",
    "ETH-USDT-SWAP": "ETH-USDT-SWAP",
    "LINK": "LINK-USDT-SWAP",
    "LINK-USDT-SWAP": "LINK-USDT-SWAP",
    "XRP": "XRP-USDT-SWAP",
    "XRP-USDT-SWAP": "XRP-USDT-SWAP",
    "AVAX": "AVAX-USDT-SWAP",
    "AVAX-USDT-SWAP": "AVAX-USDT-SWAP",
    "DOGE": "DOGE-USDT-SWAP",
    "DOGE-USDT-SWAP": "DOGE-USDT-SWAP",
    "BNB": "BNB-USDT-SWAP",
    "BNB-USDT-SWAP": "BNB-USDT-SWAP",
    "TQQQ": "TQQQ-USDT-SWAP",
    "TQQQ-USDT-SWAP": "TQQQ-USDT-SWAP",
    "NVDA": "NVDA-USDT-SWAP",
    "NVDA-USDT-SWAP": "NVDA-USDT-SWAP",
    "TSLA": "TSLA-USDT-SWAP",
    "TSLA-USDT-SWAP": "TSLA-USDT-SWAP",
    "PLTR": "PLTR-USDT-SWAP",
    "PLTR-USDT-SWAP": "PLTR-USDT-SWAP",
    "MSTR": "MSTR-USDT-SWAP",
    "MSTR-USDT-SWAP": "MSTR-USDT-SWAP",
    "COIN": "COIN-USDT-SWAP",
    "COIN-USDT-SWAP": "COIN-USDT-SWAP",
    "QQQ": "QQQ-USDT-SWAP",
    "QQQ-USDT-SWAP": "QQQ-USDT-SWAP",
}


_SYM_RE = re.compile(r"^[A-Z0-9]{1,15}$")


def resolve_inst(symbol: str) -> str | None:
    """PA 代码 -> OKX 永续 instId。表里的照表；r3.8（候选池加大）起其他代码按 {代码}-USDT-SWAP，认不出返回 None。"""
    if symbol in _INST_MAP:
        return _INST_MAP[symbol]
    s = str(symbol or "").strip().upper()
    if s.endswith("-USDT-SWAP") and _SYM_RE.match(s[:-len("-USDT-SWAP")]):
        return s
    if s.endswith("-USDT") and _SYM_RE.match(s[:-len("-USDT")]):
        return s + "-SWAP"
    return f"{s}-USDT-SWAP" if _SYM_RE.match(s) else None


class OKXSource(DataSource):
    """K-lines from OKX public market candles via the OKX CLI."""

    def __init__(self, cli: str = "okx") -> None:
        self._cli = cli
        self._inst_id: str = ""
        self._timeframe: str = ""
        self._connected: bool = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def connect(self) -> None:
        if shutil.which(self._cli) is None:
            raise DataSourceTransientError(
                f"OKX CLI not found ({self._cli}) — market candles unavailable"
            )
        self._connected = True
        logger.info("OKXSource connected (okx CLI available)")

    def disconnect(self) -> None:
        self._connected = False
        logger.info("OKXSource disconnected")

    # ── Discovery ─────────────────────────────────────────────────────────────
    def list_symbols(self) -> list[str]:
        return list(_INST_MAP.keys())

    def supported_timeframes(self) -> list[str]:
        return list(_TF_MAP.keys())

    # ── Subscription ──────────────────────────────────────────────────────────
    def subscribe(self, symbol: str, timeframe: str) -> None:
        inst = resolve_inst(symbol)
        if inst is None:
            raise ValueError(
                f"Unsupported symbol: {symbol!r}. Use one of {list(_INST_MAP)} or a plain ticker"
            )
        if timeframe not in _TF_MAP:
            raise ValueError(
                f"Unsupported timeframe: {timeframe!r}. Use one of {list(_TF_MAP)}"
            )
        self._inst_id = inst
        self._timeframe = timeframe
        logger.info("OKXSource subscribed: %s %s", self._inst_id, timeframe)

    def unsubscribe(self) -> None:
        self._inst_id = ""
        self._timeframe = ""
        logger.info("OKXSource unsubscribed")

    # ── Data fetch ────────────────────────────────────────────────────────────
    def latest_snapshot(self, n: int) -> list[KlineBar]:
        """Return *n* bars newest-first; bars[0] is the forming bar."""
        if not self._connected:
            raise DataSourceTransientError("Not connected — call connect() first")
        if not self._inst_id or not self._timeframe:
            raise DataSourceTransientError("Not subscribed — call subscribe() first")

        bar = _TF_MAP[self._timeframe]
        try:
            r = subprocess.run(
                [self._cli, "--json", "market", "candles", self._inst_id,
                 "--bar", bar, "--limit", str(n + 10)],
                capture_output=True, text=True, timeout=60,
            )
            rows = json.loads(r.stdout)
        except Exception as exc:
            raise DataSourceTransientError(f"OKX candles fetch failed: {exc}") from exc
        if not rows:
            raise DataSourceTransientError(
                f"OKX returned no candles for {self._inst_id} {bar}"
            )

        bars: list[KlineBar] = []
        for i, row in enumerate(rows):
            try:
                ts_ms = int(row[0])
                o, h, l, c = (float(row[1]), float(row[2]),
                              float(row[3]), float(row[4]))
                vol = float(row[5])
                closed = str(row[8]) == "1"
            except (IndexError, TypeError, ValueError):
                continue
            bars.append(
                normalize_kline_bar(
                    KlineBar(
                        seq=i + 1,
                        ts_open=ts_ms,
                        open=o,
                        high=h,
                        low=l,
                        close=c,
                        volume=vol,
                        closed=closed,
                    )
                )
            )
            if len(bars) >= n:
                break
        return bars
