#!/usr/bin/env python3
"""Safe cross-platform launcher for the validated macro_trend_3r profile.

Defaults:
  - PA_ENTRY_PROFILE = "macro_trend_3r"  (4H+1H Brooks + 4H/1D resonance + stop>=1% + 3R target)
  - PA_OKX_PROFILE   = "demo"            (OKX Demo Trading; live requires --i-accept-live-risk)
  - PA_BASE_DIR / PA_GUARD_BASE          (current repository directory, portable across OSes)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run PA_MUSE optimized macro_trend_3r cycle (Demo by default)")
    ap.add_argument("--profile", default="demo", help="OKX CLI profile name (default: demo)")
    ap.add_argument("--i-accept-live-risk", action="store_true",
                    help="Required safety flag when --profile is not 'demo'")
    ap.add_argument("--dry-shadow", action="store_true",
                    help="Run rules analysis only (SIGNAL_SOURCE=off) without placing any orders")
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
        cycle.SIGNAL_SOURCE = "off"
    return cycle.main()


if __name__ == "__main__":
    raise SystemExit(main())
