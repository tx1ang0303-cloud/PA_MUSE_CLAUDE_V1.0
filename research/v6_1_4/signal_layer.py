"""Offline, causal SOXL structural retest candidates. No order or network APIs.

Input: N x 3 integer ticks (second low, high, last). Row zero starts on
a 15-minute clock boundary. All zeros means the full feed saw no trade.
Negative values (missing coverage) are rejected. A timestamp ending in
_s means seconds elapsed since start, exclusive bar end. Both periods
aggregate the same underlying trades. Signal and 5m anchor bars do not
overlap. Only fully elapsed bars participate.
"""
import argparse
from collections import Counter, deque
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np

FIELDS = ["signal_s", "side", "entry", "stop", "target", "anchor_s", "level",
          "w", "touch_s", "touch_extreme", "peak", "anchor_close", "trend",
          "confirm_period", "signal_close"]


def bars(sec, period):
    n = len(sec) // period
    rows = sec[:n * period].reshape(n, period, 3)
    traded = rows[:, :, 0] > 0
    highs = rows[:, :, 1].max(axis=1)
    lows = np.min(rows[:, :, 0], where=traded, axis=1, initial=np.iinfo(sec.dtype).max)
    lows[highs == 0] = 0
    last = period - 1 - traded[:, ::-1].argmax(axis=1)
    closes = rows[np.arange(n), last, 2]
    return np.stack([lows, highs, closes], axis=1).tolist()


def trend_at(bars_15m, t):
    k = t // 900
    if k < 3:
        return "unknown"
    a, b, c = bars_15m[k - 3:k]
    if min(a[0], b[0], c[0]) == 0:
        return "unknown"
    if a[0] < b[0] < c[0] and a[1] < b[1] < c[1]:
        return "up"
    if a[0] > b[0] > c[0] and a[1] > b[1] > c[1]:
        return "down"
    return "neutral"


def orient(bar, sign):
    lo, hi, close = bar
    return (lo, hi, close) if sign == 1 else (-hi, -lo, -close)


@dataclass
class Level:
    # Signed price coordinates: short resistance is mirrored to support.
    t: int
    level: int
    w: int
    anchor_close: int
    best: int
    touch_s: int = 0
    extreme: int = 0
    peak: int = 0


def retest(level, bar, t, sign):
    """Returns next level and candidate, on a completed traded micro bar."""
    z = level
    lo, hi, close = orient(bar, sign)
    bottom, top = z.level - z.w, z.level + z.w
    if close < bottom:
        return None, None
    if z.touch_s == 0 and lo <= top:
        z.touch_s = t
        z.extreme, z.peak = lo, z.best
    z.best = max(z.best, hi)
    if z.touch_s == 0:
        return z, None
    z.extreme = min(z.extreme, lo)
    if close <= top:
        return z, None
    entry, stop, target = z.level + 1, min(bottom, z.extreme) - 1, z.peak - 1
    if target <= entry:
        # This excursion ended without a valid target. Wait for a new touch.
        z.touch_s = 0
        return z, None
    return None, dict(signal_s=t, side="long" if sign == 1 else "short",
                      entry=entry*sign, stop=stop*sign, target=target*sign,
                      anchor_s=z.t, level=z.level*sign, w=z.w, touch_s=z.touch_s,
                      touch_extreme=z.extreme*sign, peak=z.peak*sign,
                      anchor_close=z.anchor_close*sign, signal_close=close*sign)


def promote(z, bar, prev, t, sign, w):
    lo, _, close = orient(bar, sign)
    previous_lo, _, _ = orient(prev, sign)
    if lo > previous_lo or close < lo + 2*w:
        return z
    if z is not None and abs(lo-z.level) <= z.w:
        return z
    return Level(t, lo, w, close, close)


def generate(sec, confirm_period=15):
    if confirm_period not in (15, 60):
        raise ValueError("expected 15s or 60s")
    if sec.ndim != 2 or sec.shape[1] != 3 or sec.dtype.kind != "i":
        raise ValueError("expected signed integer seconds in low, high, close order")
    lo, hi, close = sec.T
    if np.any((lo < 0) | (close < lo) | (hi < close) | ((lo == 0) & (hi != 0))):
        raise ValueError("unknown coverage or invalid prices")
    period = confirm_period
    micro, five, fifteen = bars(sec, period), bars(sec, 300), bars(sec, 900)
    levels = {1: None, -1: None}
    prev = None
    trs = deque(maxlen=14)
    candidates = []
    for i, bar in enumerate(micro, start=1):
        t = i*period
        if bar[0]:
            for sign in (1, -1):
                if levels[sign] is None:
                    continue
                levels[sign], row = retest(levels[sign], bar, t, sign)
                if row is not None:
                    row.update(trend=trend_at(fifteen, t), confirm_period=period)
                    candidates.append(row)
        if t % 300:
            continue
        full = five[t // 300 - 1]
        if full[0] == 0:
            continue
        if prev is not None:
            trs.append(max(full[1], prev[2])-min(full[0], prev[2]))
            if len(trs) == 14:
                w = max(1, (sum(trs)+69)//70)  # ceil(0.20 * mean TR in ticks)
                for sign in (1, -1):
                    levels[sign] = promote(levels[sign], full, prev, t, sign, w)
        prev = full
    return candidates


def load_days(path, start=date(2026, 11, 6), days=30):
    pieces = []
    for n in range(days):
        day = start + timedelta(days=n)
        with np.load(path / (str(day)+".npz"), allow_pickle=False) as z:
            data = z["sec"]
            if data.shape != (86400, 3):
                raise ValueError(f"incomplete day {day}")
            pieces.append(data)
    return np.concatenate(pieces)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="directory containing day.npz second arrays")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 6))
    p.add_argument("--days", type=int, default=30)
    args = p.parse_args()
    sec = load_days(args.data, args.start, args.days)
    args.out.mkdir(exist_ok=True, parents=True)
    for period in (15, 60):
        rows = generate(sec, period)
        with open(args.out / f"candidates_{period}s.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(dict(period=period, n=len(rows), side=Counter(r["side"] for r in rows),
                              trend=Counter(r["trend"] for r in rows))))


if __name__=="__main__":
    main()
