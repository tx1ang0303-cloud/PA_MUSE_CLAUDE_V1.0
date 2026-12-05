#!/usr/bin/env python3
"""Launcher for the macro_trend_3r profile, with an account-free signal preview.

Defaults:
  - PA_ENTRY_PROFILE = "macro_trend_3r"  (4H+1H Brooks + 4H/1D resonance + stop>=1% + 3R target)
  - PA_OKX_PROFILE   = "demo"            (OKX Demo Trading; live requires --i-accept-live-risk)
  - PA_BASE_DIR / PA_GUARD_BASE          (current repository directory, portable across OSes)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def _preview(cycle) -> int:
    """One pass over market signals only. Never enter the trading loop."""
    import pa_rules_run

    modes = cycle.active_modes()
    jobs = {}
    if "stocks" in modes:
        jobs["stocks"] = cycle._CORE_STOCKS
    if "crypto" in modes and cycle.crypto_entries_enabled():
        jobs["crypto4h"] = jobs["crypto"] = cycle._CORE_CRYPTO
    markets = {}
    for market, pool in jobs.items():
        cfg = cycle.MARKET_RULES[market]
        symbols = [f"{s['symbol']}:{s['tick_sz']}" for s in pool]
        markets[market] = pa_rules_run.run(
            symbols, timeframe=cfg["timeframe"], stance=cfg["stance"],
            early_timeframe=cfg["early_timeframe"], trend_timeframe=cfg["trend_timeframe"],
        )
    errors = sum(r["outcome"] == "error" for rows in markets.values() for r in rows)
    print(json.dumps({"mode": "dry-shadow", "scope": "core_signals_only",
                      "error_count": errors, "markets": markets}, ensure_ascii=False))
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run PA_MUSE optimized macro_trend_3r cycle (Demo by default)")
    ap.add_argument("--profile", default="demo", help="OKX CLI profile name (default: demo)")
    ap.add_argument("--i-accept-live-risk", action="store_true",
                    help="Required safety flag when --profile is not 'demo'")
    ap.add_argument("--dry-shadow", action="store_true",
                    help="Preview core market signals as JSON without account, order or protection calls. "
                         "Skips portfolio filters. Public market history caches may refresh.")
    args = ap.parse_args(argv)

    if args.profile != "demo" and not args.i_accept_live_risk:
        print("ERROR: Refusing to run non-demo profile without --i-accept-live-risk.", file=sys.stderr)
        return 2

    os.environ["PA_ENTRY_PROFILE"] = "macro_trend_3r"
    os.environ["PA_OKX_PROFILE"] = args.profile
    os.environ.setdefault("PA_BASE_DIR", str(HERE))
    os.environ.setdefault("PA_GUARD_BASE", str(HERE))
    os.environ.setdefault("PA_EQUATION_INCLUDE_COSTS", "1")

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))

    import auto_trade_cycle as cycle
    if args.dry_shadow:
        return _preview(cycle)
    return cycle.scheduled_main()


if __name__ == "__main__":
    raise SystemExit(main())
