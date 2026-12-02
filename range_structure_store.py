"""Persist structural range checkpoints separately from exchange order state."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from pa_agent.data.bar_close_wait import timeframe_to_seconds
from pa_agent.data.okx_source import resolve_inst
from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS, compute_indicators

from range_structure import update_structure


class SnapshotUnavailable(ValueError):
    """No new order may rely on this snapshot."""

    def __init__(self, message, last_ts=None):
        super().__init__(message)
        self.last_ts = last_ts


def _step_ms(timeframe):
    # OKX uses uppercase M for calendar months. They have no fixed duration.
    seconds = timeframe_to_seconds(timeframe)
    if str(timeframe).endswith("M") or not seconds or seconds <= 0:
        raise ValueError(f"Unsupported fixed timeframe {timeframe!r}")
    return seconds * 1000


def fetch_confirmed_frame(symbol, timeframe, count):
    """Only trust the exchange's close flag, including at an interval boundary."""
    from pa_agent.data.okx_source import OKXSource
    from pa_agent.data.snapshot import build_analysis_frame

    src = OKXSource()
    src.connect()
    try:
        src.subscribe(symbol, timeframe)
        raw = src.latest_snapshot(count + 60)
    finally:
        src.disconnect()
    closed = [bar for bar in raw if bar.closed]
    continuous = _continuous_suffix(closed, _step_ms(timeframe))
    available = min(count, len(closed))
    # A hole confined to the invisible warm-up window still affects EMA/ATR.
    if len(continuous) >= available:
        closed = continuous
    frame = build_analysis_frame(closed, available, symbol, timeframe)
    if frame is None:
        raise SnapshotUnavailable("没有可用的交易所已收盘 K 线")
    return frame


def _continuous_suffix(bars, step):
    """Newest first. Keep the segment after the most recent missing candle."""
    if not bars or any(not bar.closed for bar in bars):
        raise SnapshotUnavailable("结构快照为空或含未收盘 K 线")
    end = len(bars)
    for i in range(1, len(bars)):
        gap = bars[i - 1].ts_open - bars[i].ts_open
        if gap <= 0 or gap % step:
            raise SnapshotUnavailable("结构快照含重复、乱序或时间间隔异常的 K 线")
        if gap != step and end == len(bars):
            end = i
    return bars[:end]


def _ohlcv(bar):
    return [bar.open, bar.high, bar.low, bar.close, bar.volume]


def evaluate(db_path, frame, tick, decide, *, now_ms=None):
    """Serialize a symbol's read/update/decision; pass now_ms for historical replay.

    A fresh duplicate can reproduce a decision after a process restart. Older
    snapshots and candles at least one whole interval late never generate a plan.
    """
    step = _step_ms(frame.timeframe)
    bars = _continuous_suffix(frame.bars, step)
    had_gap = len(bars) < len(frame.bars)
    before_gap = int(frame.bars[len(bars)].ts_open) if had_gap else None
    ts = int(bars[0].ts_open)
    # The CLI accepts BTC, BTC-USDT and BTC-USDT-SWAP for the same contract.
    key = (resolve_inst(frame.symbol) or frame.symbol.upper(), frame.timeframe.lower())
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""CREATE TABLE IF NOT EXISTS range_checkpoints (
            symbol TEXT NOT NULL, timeframe TEXT NOT NULL, last_ts INTEGER NOT NULL,
            segment_start INTEGER NOT NULL, state TEXT NOT NULL, last_bar TEXT NOT NULL,
            before_gap INTEGER,
            PRIMARY KEY (symbol, timeframe))""")
        saved = conn.execute("""SELECT last_ts, segment_start, state, last_bar, before_gap FROM range_checkpoints
            WHERE symbol=? AND timeframe=?""", key).fetchone()
        last_ts = saved[0] if saved else None
        clock = int(time.time() * 1000) if now_ms is None else now_ms
        if ts + step > clock:
            raise SnapshotUnavailable("最新 K 线尚未走完该周期", last_ts)
        if clock >= ts + 2 * step:
            raise SnapshotUnavailable("行情过期，未取得最近一个已结束周期的数据", last_ts)
        if saved and ts < last_ts:
            raise SnapshotUnavailable("行情早于已处理的收盘棒，保留较新状态", last_ts)

        if saved and (ts - last_ts) % step:
            raise SnapshotUnavailable("快照与存档 K 线的周期开盘时间未对齐", last_ts)
        first = int(bars[-1].ts_open)
        resume = saved is not None and first <= last_ts + step
        if resume:
            previous = json.loads(saved[2])
            if previous.get("last_ts") != last_ts:
                raise ValueError("结构检查点时间戳不一致")
            segment_start = saved[1]
            overlap = next((bar for bar in bars if bar.ts_open == last_ts), None)
            if overlap is not None and _ohlcv(overlap) != json.loads(saved[3]):
                raise SnapshotUnavailable("上次确认收盘的 K 线数据已变更，等待连续的新快照", last_ts)
            before_gap = saved[4]
            if before_gap is not None:
                bars = [bar for bar in bars if bar.ts_open >= segment_start]
        else:
            previous, segment_start = None, first
            if saved:
                before_gap = max(last_ts, before_gap) if before_gap is not None else last_ts

        fresh_bars = [bar for bar in reversed(bars) if not resume or bar.ts_open > last_ts]
        state = update_structure(previous, fresh_bars, tick=tick)
        if state.get("last_ts") != ts:
            raise ValueError("结构计算后的时间戳与快照不一致")

        # Preserve normal source-warmed indicators. After a gap their invisible
        # warm-up window must also lie inside this uninterrupted segment.
        safe_frame = frame
        if had_gap or (before_gap is not None and bars[-1].ts_open - INDICATOR_WARMUP_BARS * step < segment_start):
            safe_bars = tuple(bars)
            safe_frame = replace(frame, bars=safe_bars, indicators=compute_indicators(safe_bars))
        result = decide(safe_frame, tick, structure=state)
        if now_ms is None and int(time.time() * 1000) >= ts + 2 * step:
            raise SnapshotUnavailable("完成计算时已进入下一收盘周期", last_ts)
        if before_gap is not None:
            result["structure_recovery"] = {"reason": "missing_bars", "before_gap_ts": before_gap,
                                            "segment_start_ts": segment_start,
                                            "missing_bars": (segment_start - before_gap) // step - 1}
        if fresh_bars:
            conn.execute("""INSERT OR REPLACE INTO range_checkpoints
                (symbol, timeframe, last_ts, segment_start, state, last_bar, before_gap)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (*key, ts, segment_start, json.dumps(state, allow_nan=False, separators=(",", ":")),
                 json.dumps(_ohlcv(bars[0]), allow_nan=False), before_gap))
    return result
