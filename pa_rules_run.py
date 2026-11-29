#!/usr/bin/env python3
"""规则引擎的运行入口（2026-11-29 r2.6；r2.7 加盯盘周期、档位、日线均线）：拉 OKX K 线 →
brooks_rules.decide → 写 JSON。不调用模型、不花 token、不下单；周期脚本每个 PA 轮次按市场各调用一次。

用法：.venv-pa/bin/python pa_rules_run.py --timeframe 1h [--early-timeframe 15m] [--stance 均衡]
          [--trend-timeframe 1d] --out rules_out/crypto.json SYMBOL:TICK [SYMBOL:TICK ...]
  币：  --timeframe 1h --early-timeframe 15m --stance 均衡        （均线用 1H 自己的收盘价）
  股票：--timeframe 15m --stance 均衡 --trend-timeframe 1d          （均线用日线）
  区间：--range --timeframe 5m                                       （r3.0 股票区间系统，两头挂单）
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


CLOSES_SRC: dict = {}   # r3.2：每个标的日线均线用的是哪份数据（yahoo / cache / okx-perp / okx）


def fetch_closes(sym: str, timeframe: str, n: int = 40) -> list:
    """最近 n 根已收盘 K 线的收盘价（新到旧），用来算均线（股票日线 520 / 多头排列）。
    r3.2（用户“历史数据也要考虑的”“以日线为主要”）：股票的日线用正股三年的日线（按正股交易日，不含合约周末那几根），
    拉不到再用 OKX 合约自己的日线。"""
    if timeframe.lower() == "1d":
        try:
            import market_history
            if sym.upper() in market_history.STOCK_SYMBOLS:
                ser = market_history.series(sym, f"{sym.upper()}-USDT-SWAP", "1d")
                c = [r[4] for r in reversed(ser["rows"])]
                if len(c) >= 23:
                    CLOSES_SRC[sym] = ser["source"]
                    return c[:max(n, 23)]
        except Exception:
            pass
    CLOSES_SRC[sym] = "okx"
    from pa_agent.data.okx_source import OKXSource
    src = OKXSource()
    src.connect()
    try:
        src.subscribe(sym, timeframe)
        raw = src.latest_snapshot(n)
    finally:
        try:
            src.disconnect()
        except Exception:
            pass
    return [b.close for b in raw if getattr(b, "closed", True)]


def run(symbols, timeframe: str = "15m", bars: int = 100, fetch=None, early_timeframe: str | None = None,
        stance: str = brooks_rules.DEFAULT_STANCE, trend_timeframe: str | None = None, closes=None) -> list:
    fetch = fetch or (lambda sym, tf: pa_headless_run.fetch_frame(sym, tf, bars, "okx")[0])
    closes = closes or fetch_closes
    out = []
    for spec in symbols:
        sym, _, tick = str(spec).partition(":")
        t0 = time.time()
        try:
            frame = fetch(sym, timeframe)
            early = fetch(sym, early_timeframe) if early_timeframe else None
            trend = brooks_rules.ma_state(closes(sym, trend_timeframe)) if trend_timeframe else None
            res = brooks_rules.decide(frame, float(tick) if tick else None, early_frame=early,
                                      stance=stance, trend_ma=trend)
            res["k1_ts"] = frame.bars[0].ts_open
            res["k1_close"] = frame.bars[0].close
            if trend:
                res["trend_ma"] = dict(trend, src=CLOSES_SRC.get(sym))
        except Exception as e:   # 单个标的出错不影响其他标的
            res = {"engine": brooks_rules.ENGINE_VERSION, "stance": stance, "outcome": "error",
                   "reason": f"{type(e).__name__}: {e}"[:300], "checks": [], "setup": None, "plan": None}
        res.update({"symbol": sym, "timeframe": timeframe, "early_timeframe": early_timeframe,
                    "elapsed_s": round(time.time() - t0, 2)})
        out.append(res)
    return out


def run_range(symbols, timeframe: str = "5m", bars: int = 160, fetch=None) -> list:
    """区间系统（r3.0）：每个标的跑 brooks_rules.decide_range，结论里 plans 有两头的挂单计划。"""
    fetch = fetch or (lambda sym, tf: pa_headless_run.fetch_frame(sym, tf, bars, "okx")[0])
    out = []
    for spec in symbols:
        sym, _, tick = str(spec).partition(":")
        t0 = time.time()
        try:
            frame = fetch(sym, timeframe)
            res = brooks_rules.decide_range(frame, float(tick) if tick else None)
            res["k1_ts"] = frame.bars[0].ts_open
            res["k1_close"] = frame.bars[0].close
        except Exception as e:   # 单个标的出错不影响其他标的
            res = {"engine": brooks_rules.ENGINE_VERSION, "kind": "range", "stance": "区间",
                   "outcome": "error", "reason": f"{type(e).__name__}: {e}"[:300], "checks": [],
                   "setup": None, "plan": None, "plans": {}, "range": None}
        res.update({"symbol": sym, "timeframe": timeframe, "elapsed_s": round(time.time() - t0, 2)})
        out.append(res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Brooks 规则引擎（不调用模型、不下单）")
    ap.add_argument("symbols", nargs="+", help="SYMBOL:TICK，例如 BTC:0.1")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--early-timeframe", default="")
    ap.add_argument("--stance", default=brooks_rules.DEFAULT_STANCE, choices=list(brooks_rules.STANCES))
    ap.add_argument("--trend-timeframe", default="")
    ap.add_argument("--range", action="store_true", help="区间系统（r3.0）：两头挂单的区间判断")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.range:
        results = run_range(args.symbols, args.timeframe)
    else:
        results = run(args.symbols, args.timeframe, early_timeframe=args.early_timeframe or None,
                      stance=args.stance, trend_timeframe=args.trend_timeframe or None)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps([{k: r.get(k) for k in ("symbol", "outcome", "setup", "reason")} for r in results],
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
