#!/usr/bin/env python3
"""规则引擎的运行入口（2026-11-29 r2.6；r2.7 加盯盘周期、档位、日线均线）：拉 OKX K 线 →
brooks_rules.decide → 写 JSON。周期脚本在宏观模式用 --paired-route 同轮计算币种 4H 和 1H 结论。

用法：.venv-pa/bin/python pa_rules_run.py --timeframe 1h [--early-timeframe 15m] [--stance 均衡]
          [--trend-timeframe 1d] --out rules_out/crypto.json SYMBOL:TICK [SYMBOL:TICK ...]
  币：  --timeframe 1h --early-timeframe 15m --stance 均衡        （均线用 1H 自己的收盘价）
  股票：--timeframe 15m --stance 均衡 --trend-timeframe 1d          （均线用日线）
  区间：--range --timeframe 5m                                       （r3.0 股票区间系统，两头挂单）
  结构区间：--range --timeframe 5m --range-mode structure
  CLI 默认 structure，PA_RANGE_MODE=fixed60 可回退。PA_RANGE_STATE_DB 可指定独立检查点库。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
import rule_entry_trace as entry_trace  # noqa: E402


CLOSES_SRC: dict = {}   # r3.2：每个标的日线均线用的是哪份数据（yahoo / cache / okx-perp / okx）


def fetch_closes(sym: str, timeframe: str, n: int = 40, *, load_raw=None) -> list:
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
    raw = (load_raw or pa_headless_run.fetch_raw)(sym, timeframe, n, "okx")
    return [b.close for b in raw if getattr(b, "closed", True)]


def _attach_macro_probe(result, frame, tick, early, stance, trend, htf_4h, htf_1d):
    """Observe alternative gates on the same closed frames, with zero extra public queries.

    Only blocked macro decisions are examined. No candidate is copied into
    the executable plan, and a failure cannot invalidate the original result.
    """
    ctx = result.get("macro_context")
    if not isinstance(ctx, dict):
        return
    gates = [ctx.get(tf) or {} for tf in ("4h", "1d")]
    if not all(x.get("available") is True for x in gates):
        result["macro_probe"] = {"status": "missing_context"}
        return
    if all(x.get("aligned") is True for x in gates):
        return
    try:
        probe = brooks_rules.decide(frame, tick, early_frame=early, stance=stance, trend_ma=trend,
                                   htf_4h_ma=htf_4h, htf_1d_ma=htf_1d, _macro_probe=True)
        if probe.get("outcome") != "observe" or probe.get("research_only") is not True or probe.get("plan") is not None:
            raise ValueError("unexpected probe output")
        result["macro_probe"] = probe["probe"]
    except Exception:
        result["macro_probe"] = {"status": "error"}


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
            macro = brooks_rules.macro_trend_3r_profile_enabled()
            if macro:
                c4 = [b.close for b in frame.bars] if timeframe.lower() == "4h" else closes(sym, "4h")
                htf_4h = brooks_rules.ma_state(c4)
                htf_1d = trend if trend_timeframe == "1d" else brooks_rules.ma_state(closes(sym, "1d"))
                res = brooks_rules.decide(frame, float(tick) if tick else None, early_frame=early,
                                          stance=stance, trend_ma=trend, htf_4h_ma=htf_4h, htf_1d_ma=htf_1d)
            else:
                res = brooks_rules.decide(frame, float(tick) if tick else None, early_frame=early,
                                          stance=stance, trend_ma=trend)
            entry_trace.stamp(res, frame, early)
            if macro and res.get("outcome") == "wait":
                _attach_macro_probe(res, frame, float(tick) if tick else None, early, stance, trend, htf_4h, htf_1d)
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


_PERIOD_MS = {"4h": 14_400_000, "1h": 3_600_000, "15m": 900_000, "1d": 86_400_000}


def _closed_at(raw, tf, cutoff):
    """只用本批开始前已结束且交易所确认收盘的 K 线，保持 OKX 原有的日线对齐。"""
    step = _PERIOD_MS[tf]
    rows = [b for b in raw if b.closed and b.ts_open + step <= cutoff]
    if not rows or cutoff - (rows[0].ts_open + step) >= step:
        raise ValueError(f"{tf} 最近一根已收盘行情尚未确认")
    return rows


def run_pair(symbols, first, second, bars=100):
    """币种正式双路最多同时扫描两个标的。每个标的独享缓存，两路顺序与输出顺序固定。"""
    import market_history

    specs = list(symbols)
    crypto = ([(r.get("timeframe"), r.get("early_timeframe")) for r in (first, second)]
              == [("4h", "1h"), ("1h", "15m")]
              and not (first.get("trend_timeframe") or second.get("trend_timeframe"))
              and not any(str(s).partition(":")[0].upper() in market_history.STOCK_SYMBOLS for s in specs))
    cutoff = int(time.time() * 1000) if crypto else None

    def scan(spec):
        cache, frames = {}, {}

        def load_raw(sym, tf, n, source):
            key = (tf, source, cutoff if crypto else int(time.time() // 900))
            raw = cache.get(key, ())
            if len(raw) < n:
                raw = pa_headless_run.fetch_raw(sym, tf, n, source)
            rows = _closed_at(raw[:n], tf, cutoff) if crypto else raw[:n]
            if len(raw) >= n:  # 不缓存异常和短快照
                cache[key] = raw
            return rows

        def fetch(sym, tf):
            if tf in frames:
                return frames[tf]
            frame = pa_headless_run.fetch_frame(sym, tf, bars, "okx", load_raw=load_raw)[0]
            if crypto and (tf, "okx", cutoff) in cache:  # 完整快照的不可变 1h 帧两路共用
                frames[tf] = frame
            return frame

        def closes(sym, tf):
            if crypto:  # OKX 原生收盘价，不写股票历史或 CLOSES_SRC
                return [b.close for b in load_raw(sym, tf, 40, "okx")]
            return fetch_closes(sym, tf, load_raw=load_raw)

        return [run([spec], fetch=fetch, closes=closes, **route)[0] for route in (first, second)]

    if crypto and len(specs) > 1 and os.getenv("PA_TREND_READ_WORKERS", "2") == "2":
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(scan, specs))
    else:
        results = list(map(scan, specs))
    return [a for a, _ in results], [b for _, b in results]


def _range_mode(explicit):
    return explicit if explicit is not None else os.environ.get("PA_RANGE_MODE", brooks_rules.DEFAULT_RANGE_MODE)


def _observe_range(frame, tick, *, structure):
    geometry = {key: structure.get(key) for key in
                ("status", "low", "high", "last_ts", "touches_high", "touches_low", "crossings")}
    geometry.update(mode="structure", structure_id=structure.get("id"))
    return {"engine": brooks_rules.ENGINE_VERSION, "kind": "range", "stance": "区间",
            "outcome": "observe", "reason": "仅更新已收盘结构", "range": geometry,
            "checks": [], "setup": None, "plan": None, "plans": {}}


def run_range(symbols, timeframe: str = "5m", bars: int = 160, fetch=None, *,
              range_mode=None, state_db=None, now_ms=None, observe_only=False) -> list:
    """区间系统（r3.0）：每个标的跑 brooks_rules.decide_range，结论里 plans 有两头的挂单计划。"""
    mode = _range_mode(range_mode)
    if mode not in ("fixed60", "structure"):
        raise ValueError(f"未知区间模式 {mode!r}，可用 fixed60 或 structure")
    if mode == "structure":
        import range_structure_store as store
        state_db = state_db or os.environ.get("PA_RANGE_STATE_DB") or HERE / "rules_out" / "range_structure.sqlite3"
        fetch = fetch or (lambda sym, tf: store.fetch_confirmed_frame(sym, tf, bars))
    else:
        if observe_only:
            raise ValueError("区间观察需要 structure 模式")
        fetch = fetch or (lambda sym, tf: pa_headless_run.fetch_frame(sym, tf, bars, "okx")[0])
    out = []
    for spec in symbols:
        sym, _, tick = str(spec).partition(":")
        t0 = time.time()
        try:
            frame = fetch(sym, timeframe)
            tick_value = float(tick) if tick else None
            if mode == "structure":
                if frame.symbol.upper() != sym.upper() or frame.timeframe.lower() != timeframe.lower():
                    raise ValueError("行情标的或周期与请求不一致")
                tick_value = brooks_rules._tick_of(frame, tick_value)
                callback = _observe_range if observe_only else brooks_rules.decide_range
                res = store.evaluate(state_db, frame, tick_value, callback, now_ms=now_ms)
            else:
                res = brooks_rules.decide_range(frame, tick_value)
            res["k1_ts"] = frame.bars[0].ts_open
            res["k1_close"] = frame.bars[0].close
        except Exception as e:   # 单个标的出错不影响其他标的
            res = {"engine": brooks_rules.ENGINE_VERSION, "kind": "range", "stance": "区间",
                   "outcome": "error", "reason": f"{type(e).__name__}: {e}"[:300], "checks": [],
                   "setup": None, "plan": None, "plans": {}, "range": None}
            if mode == "structure" and isinstance(e, store.SnapshotUnavailable):
                res.update(outcome="wait", reason=str(e), checkpoint_ts=e.last_ts)
        if mode == "structure":
            res["range_mode"] = mode
        res.update({"symbol": sym, "timeframe": timeframe, "elapsed_s": round(time.time() - t0, 2)})
        out.append(res)
    return out


def _write_results(out, results):
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps([{k: r.get(k) for k in ("symbol", "outcome", "setup", "reason")} for r in results],
                     ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Brooks 规则引擎（不调用模型、不下单）")
    ap.add_argument("symbols", nargs="+", help="SYMBOL:TICK，例如 BTC:0.1")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--early-timeframe", default="")
    ap.add_argument("--stance", default=brooks_rules.DEFAULT_STANCE, choices=list(brooks_rules.STANCES))
    ap.add_argument("--trend-timeframe", default="")
    ap.add_argument("--range", action="store_true", help="区间系统（r3.0）：两头挂单的区间判断")
    ap.add_argument("--range-mode", choices=("fixed60", "structure"),
                    help="区间识别方式；默认取 PA_RANGE_MODE，未设置时使用 structure")
    ap.add_argument("--out", required=True)
    ap.add_argument("--paired-route", nargs=5, metavar=("OUT", "TF", "EARLY_TF", "STANCE", "TREND_TF"),
                    help="同一次运行中分析第二路宏观趋势并独立输出")
    ap.add_argument("--range-observe-only", action="store_true",
                    help="仅更新结构状态，不计算订单（需要 --range 且模式为 structure）")
    args = ap.parse_args(argv)
    if args.paired_route and (args.range or not brooks_rules.macro_trend_3r_profile_enabled()):
        ap.error("--paired-route 仅支持宏观趋势模式")
    if args.range:
        mode = _range_mode(args.range_mode)
        if mode not in ("fixed60", "structure"):
            ap.error("PA_RANGE_MODE 应为 fixed60 或 structure")
        if args.range_observe_only and mode != "structure":
            ap.error("--range-observe-only 需要 structure 模式")
        results = run_range(args.symbols, args.timeframe, range_mode=mode, observe_only=args.range_observe_only)
    else:
        if args.range_mode is not None or args.range_observe_only:
            ap.error("--range-mode 和 --range-observe-only 需要 --range")
        route = dict(timeframe=args.timeframe, early_timeframe=args.early_timeframe or None,
                     stance=args.stance, trend_timeframe=args.trend_timeframe or None)
        if args.paired_route:
            out, tf, early, stance, trend = args.paired_route
            if stance not in brooks_rules.STANCES or Path(out).resolve() == Path(args.out).resolve():
                ap.error("第二路需要有效的档位和独立输出路径")
            second = dict(timeframe=tf, early_timeframe=early or None, stance=stance, trend_timeframe=trend or None)
            first_results, second_results = run_pair(args.symbols, route, second)
            _write_results(args.out, first_results)
            _write_results(out, second_results)
            return 0
        results = run(args.symbols, **route)
    _write_results(args.out, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
