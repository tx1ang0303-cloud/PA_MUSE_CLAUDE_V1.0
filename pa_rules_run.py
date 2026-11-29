#!/usr/bin/env python3
"""规则引擎的运行入口（2026-11-29 r2.6）：拉 OKX K 线 → brooks_rules.decide → 写 JSON。
不调用模型、不花 token、不下单；周期脚本在影子模式下每个 PA 轮次调用一次（一次跑完本轮全部标的）。

用法：.venv-pa/bin/python pa_rules_run.py --timeframe 15m --out rules_out/latest.json SYMBOL:TICK [SYMBOL:TICK ...]
  例：pa_rules_run.py --out rules_out/latest.json BTC:0.1 ETH:0.01 SOXL:0.01
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# 与线上 PA 一致：交易者方程和最小止损按扣成本校验（见 trade_metrics.EQUATION_COSTS_ENV）
os.environ.setdefault("PA_EQUATION_INCLUDE_COSTS", "1")

import pa_headless_run  # noqa: E402  副作用：PyQt6 空壳 + PA_Agent 进 sys.path；fetch_frame 复用
import brooks_rules  # noqa: E402


def run(symbols, timeframe: str = "15m", bars: int = 100, fetch=None) -> list:
    fetch = fetch or (lambda sym, tf: pa_headless_run.fetch_frame(sym, tf, bars, "okx")[0])
    out = []
    for spec in symbols:
        sym, _, tick = str(spec).partition(":")
        t0 = time.time()
        try:
            frame = fetch(sym, timeframe)
            res = brooks_rules.decide(frame, float(tick) if tick else None)
            res["k1_ts"] = frame.bars[0].ts_open
            res["k1_close"] = frame.bars[0].close
        except Exception as e:   # 单个标的出错不影响其他标的
            res = {"engine": brooks_rules.ENGINE_VERSION, "outcome": "error",
                   "reason": f"{type(e).__name__}: {e}"[:300], "checks": [], "setup": None, "plan": None}
        res.update({"symbol": sym, "timeframe": timeframe, "elapsed_s": round(time.time() - t0, 2)})
        out.append(res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Brooks 规则引擎（不调用模型、不下单）")
    ap.add_argument("symbols", nargs="+", help="SYMBOL:TICK，例如 BTC:0.1")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    results = run(args.symbols, args.timeframe)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps([{k: r.get(k) for k in ("symbol", "outcome", "setup", "reason")} for r in results],
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
