"""Observe the fixed 8+8 range research universe once using public closed candles.

All instrument tasks share a 5m anchor and HTTP pacing. Time of observation
is recorded independently for each instrument. No scheduler or broker import.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

from .range_mtf_cycle import fetch_page, run_one, safe_error
from .range_mtf_pool import CRYPTO_SYMBOLS, STOCK_SYMBOLS, SYMBOLS

FIVE_MS = 300_000
WORKERS = 4
REQUEST_INTERVAL = 0.35
FETCH_BUDGET = 90
EXIT = {"complete": 0, "partial": 3, "failed": 1}


def select_symbols(spec=None):
    """Resolve the exact configured subset. Invalid tokens never enable the full pool."""
    if spec is None:
        return SYMBOLS
    if not isinstance(spec, str):
        spec = " ".join(spec)
    selected = set()
    for token in re.split(r"[,\s]+", spec.strip().upper()):
        if not token:
            continue
        symbol = token if token.endswith("-USDT-SWAP") else token+"-USDT-SWAP"
        if symbol not in SYMBOLS:
            raise ValueError("unknown research symbol")
        if symbol in selected:
            raise ValueError("duplicate research symbol")
        selected.add(symbol)
    if not selected:
        raise ValueError("empty research symbol list")
    return tuple(k for k in SYMBOLS if k in selected)


def dispatch_order(selected, asof_ms):
    stocks = [s for s in STOCK_SYMBOLS if s in selected]
    crypto = [s for s in CRYPTO_SYMBOLS if s in selected]
    order = [s for pair in zip_longest(stocks, crypto) for s in pair if s is not None]
    offset = asof_ms // FIVE_MS % len(order)
    return order[offset:] + order[:offset]


def select_anchor(clock, sleep):
    now_ms = int(clock()*1000)
    asof = (now_ms + 10_000) // FIVE_MS * FIVE_MS
    wait = (asof + 3000 - now_ms)/1000
    if wait > 0:
        sleep(wait)
    if not asof <= int(clock()*1000) < asof+FIVE_MS:
        raise ValueError("anchor has not closed or has expired")
    return asof


class PacedFetch:
    """All pages, including fallback pages, share one start-time budget."""
    def __init__(self, fetch, *, monotonic=time.monotonic, sleep=time.sleep):
        self.fetch = fetch
        self.lock = threading.Lock()
        self.monotonic, self.sleep = monotonic, sleep
        self.next = monotonic()
        self.deadline = self.next + FETCH_BUDGET
        self.requests = 0

    def __call__(self, *args, **kwargs):
        with self.lock:
            now = self.monotonic()
            if max(self.next, now) >= self.deadline:
                raise TimeoutError("batch_deadline")
            if now < self.next:
                self.sleep(self.next - now)
            now = self.monotonic()
            if now >= self.deadline:
                raise TimeoutError("batch_deadline")
            self.next = now + REQUEST_INTERVAL
            self.requests += 1
        return self.fetch(*args, **kwargs)


def run_batch(directory=None, symbols=None, *, fetch=fetch_page, clock=time.time, sleep=time.sleep):
    selected = select_symbols(symbols)
    asof = select_anchor(clock, sleep)
    order = dispatch_order(selected, asof)
    paced = PacedFetch(fetch)

    def one(symbol):
        try:
            if not asof <= int(clock()*1000) < asof + FIVE_MS:
                raise TimeoutError("expired_anchor")
            obs = run_one(symbol, asof, directory, fetch=paced, clock=clock)
            complete = (obs["trend_status"] == "ok"
                        and all(obs["micro_status"].get(tf) == "ok" for tf in ("1m", "15s")))
            return dict(status="complete" if complete else "partial", observation=obs)
        except Exception as exc:
            return dict(status="failed", error=safe_error(exc), failed_ms=int(clock()*1000))

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(order))) as pool:
        results = dict(zip(order, pool.map(one, order)))
    counts = {s:sum(1 for r in results.values() if r["status"]==s) for s in EXIT}
    status = ("complete" if counts["complete"] == len(order) else
              "failed" if counts["failed"] == len(order) else "partial")
    return dict(mode="research_only", status=status, asof_ms=asof, finished_ms=int(clock()*1000),
                counts=counts, requests=paced.requests, dispatch_order=order, results=results)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", help="Bases or complete contract IDs, comma/space separated. "
                    "Default is PA_RANGE_MTF_SYMBOLS or all 16.")
    ap.add_argument("--journal",type=Path,help="Independent research directory. Omit for stdout only.")
    args=ap.parse_args(argv)
    try:
        selected = select_symbols(args.symbols if args.symbols else os.getenv("PA_RANGE_MTF_SYMBOLS"))
    except ValueError as e:
        ap.error(str(e))
    try:
        data = run_batch(args.journal, selected)
        print(json.dumps(data, allow_nan=False))
        return EXIT[data["status"]]
    except Exception as exc:
        print("Public range batch failed: "+safe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
