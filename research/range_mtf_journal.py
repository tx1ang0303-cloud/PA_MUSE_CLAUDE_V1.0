"""Multi-instrument range observation journal. Contains public market data.

Save once per 5m close, retaining the first publication time. Read-only
post-analysis consumes consecutive journal rows. Quotes and price changes
are diagnostics. A price crossing provides no proof of an executed order.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from itertools import chain
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .range_mtf_pool import SYMBOLS, instrument, ticks

FIVE = 300_000
DB_NAME = "observations.sqlite3"
MIN_FREE_BYTES = 512 * 1024**2
MODELS = ("base", "close_15s", "strict_15s", "close_1m", "strict_1m")
_price = lru_cache(maxsize=8192, typed=True)(ticks)


class LowDiskSpace(OSError):
    """The observation writer stopped to preserve space for other services."""


def journal_path(directory, symbol):
    if symbol not in SYMBOLS:
        raise ValueError("unknown journal instrument")
    return Path(directory) / symbol / DB_NAME


# Same calendar as auto_trade_cycle. Keep the journal independent of the trading process.
HOLIDAYS = frozenset("""
2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19
2026-07-03 2026-09-07 2026-11-26 2026-12-25 2027-01-01 2027-01-18
2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06
2027-11-25 2027-12-24""".split())
EARLY = frozenset({"2026-11-27", "2026-12-24", "2027-11-26"})


def session_label(ms, symbol):
    """Classify the market at the observation boundary."""
    if instrument(symbol)["asset_type"] == "crypto":
        return "crypto_24h"
    try:
        t = datetime.fromtimestamp(ms / 1000, timezone.utc).astimezone(ZoneInfo("America/New_York"))
    except ZoneInfoNotFoundError:
        return "unknown"
    day = t.date().isoformat()
    if t.year not in (2026, 2027):
        return "unknown"
    if t.weekday() >= 5 or day in HOLIDAYS:
        return "closed"
    minute = t.hour * 60 + t.minute
    if 570 <= minute < (780 if day in EARLY else 960):
        return "regular"
    if 240 <= minute < (1020 if day in EARLY else 1200):
        return "extended"
    return "closed"


def _valid_seconds(rows, asof, tick):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("expected a sequence of 1s bars")
    if not rows:
        return
    if len(rows) != 300:
        raise ValueError("incomplete 1s window")
    for i, row in enumerate(rows):
        if (not isinstance(row, (list, tuple)) or len(row) != 6 or type(row[0]) is not int
                or row[0] != asof - FIVE + 1000 * i):
            raise ValueError("1s timestamps must cover the last closed 5m")
        _, op, high, low, close, vol = row
        if (not all(type(x) in (float, int) and math.isfinite(x) for x in row[1:])
                or not 0 < low <= min(op, close) <= max(op, close) <= high or vol < 0):
            raise ValueError("invalid 1s OHLCV")
        for x in row[1:5]:
            _price(x, tick)


def _check_metadata(obs, symbol, asof, generated):
    tick = obs.get("tick_size")
    if (obs.get("symbol") != symbol or obs.get("asset_type") != instrument(symbol)["asset_type"]
            or type(asof) is not int or asof <= 0 or asof % FIVE or obs.get("asof_ms") != asof
            or type(generated) is not int or generated < asof or obs.get("expires_ms") != asof + FIVE
            or obs.get("outcome") != "observe" or not isinstance(tick, str) or _price(tick, tick) != 1):
        raise ValueError("invalid observation")
    for q in obs["sides"].values():
        if q["eligible_base"]:
            _price(q["quote"], tick)


def write_observation(directory, observation, seconds, *, generated_ms):
    """Store the first observation at this instrument and anchor. Return False on duplicates.

    seconds is [] for a feed outage, or 300 confirmed, oldest-first
    [open_ms, open, high, low, close, volume] rows for the completed anchor.
    generated_ms must be captured AFTER fetching inputs and computing the signal.
    """
    asof, symbol = observation["asof_ms"], observation["symbol"]
    db = journal_path(directory, symbol)
    _check_metadata(observation, symbol, asof, generated_ms)
    tick = observation["tick_size"]
    if tick != instrument(symbol)["tick_size"]:
        raise ValueError("instrument tick size mismatch")
    _valid_seconds(seconds, asof, tick)
    record = {"schema": 2, "asof_ms": asof, "generated_ms": generated_ms,
              "symbol": symbol, "asset_type": observation["asset_type"], "tick_size": tick,
              "session": session_label(asof, symbol), "latency_ms": generated_ms - asof,
              "seconds_status": "complete" if seconds else "missing",
              "observation": observation, "seconds": seconds}
    blob = gzip.compress(json.dumps(record, separators=(",", ":"), allow_nan=False).encode(),
                         compresslevel=6, mtime=0)
    db.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(db.parent).free < MIN_FREE_BYTES:
        raise LowDiskSpace("less than 512 MiB free on journal volume")
    with closing(sqlite3.connect(db, timeout=1)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS observations (asof_ms INTEGER PRIMARY KEY, record BLOB NOT NULL)")
        cur = con.execute("INSERT INTO observations VALUES (?,?) ON CONFLICT (asof_ms) DO NOTHING", (asof, blob))
        return cur.rowcount == 1


def read_observations(directory, symbol, *, since_ms=0, until_ms=2**63 - 1):
    """Read [since_ms, until_ms) by anchor in ascending order, without creating files."""
    db = journal_path(directory, symbol).resolve()
    if not db.is_file():
        return
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=1)) as con:
        end = con.execute("SELECT max(asof_ms) FROM observations").fetchone()[0]
        if end is None:
            return
        end = min(until_ms, end + 1)
        # Fetch bounded batches. Release the read lock while processing each batch.
        while since_ms < end:
            batch = con.execute(
                "SELECT asof_ms,record FROM observations WHERE asof_ms>=? AND asof_ms<? "
                "ORDER BY asof_ms LIMIT 64", (since_ms, end)).fetchall()
            if not batch:
                break
            for asof, blob in batch:
                r = json.loads(gzip.decompress(blob))
                if (r["schema"] != 2 or r["symbol"] != symbol or r["asof_ms"] != asof
                        or r["tick_size"] != r["observation"]["tick_size"]
                        or r["asset_type"] != r["observation"]["asset_type"]):
                    raise ValueError("inconsistent journal record")
                _check_metadata(r["observation"], symbol, asof, r["generated_ms"])
                _valid_seconds(r["seconds"], asof, r["tick_size"])
                yield r
            since_ms = asof + 1


def _when(ts, generated):
    if ts is None:
        return "none"
    if ts + 1000 <= generated:
        return "before_generation"
    if ts <= generated:
        return "same_second_unknown"
    return "after_generation"


def _protected_mark(obs, side, entry, window):
    """Offline scenario using both known 5m edges. Prices here are integer ticks."""
    own, other = ("long", "short") if side == 1 else ("short", "long")
    def px(value):
        return _price(value, obs["tick_size"])
    try:
        edge = px(obs["sides"][own]["edge"])
        target = px(obs["sides"][other]["edge"]) - side
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return {"exit_reason": "invalid_geometry"}
    stop = edge - side
    if (min(stop, target, entry) <= 0 or entry != edge + side
            or side * (target - entry) <= 0):
        return {"exit_reason": "invalid_geometry"}
    exit_px, reason = px(window[-1][4]), "time"
    for i, row in enumerate(window):
        worst, best = (px(row[3]), px(row[2])) if side == 1 else (px(row[2]), px(row[3]))
        # Adverse price of stop second covers gaps. Ignore favorable entry-second
        # excursions as they may precede entry. Require a trade through the target.
        if side * (worst - stop) <= 0:
            exit_px, reason = worst, "stop"
            break
        if i and side * (best - target) >= 1:
            exit_px, reason = target, "target"
            break
    gross = 10_000 * side * (exit_px - entry) / entry
    return {"exit_reason": reason, "stop_ticks": stop, "target_ticks": target,
            "exit_ticks": exit_px, "last_trade_second_ms": row[0],
            "gross_bp": gross, "after_7bp": gross - 7, "after_10bp": gross - 10}


def _forward(rec, nxt, later):
    """Observe each eligible base quote for 5m, then mark 300s from first crossing."""
    t, g = rec["asof_ms"], rec["generated_ms"]
    obs = rec["observation"]
    symbol, tick = obs["symbol"], obs["tick_size"]
    def future(r, at):
        if r is None or r["asof_ms"] != at:
            return [], False
        if r["observation"]["tick_size"] != tick:
            return [], True
        return r["seconds"], False
    one, changed1 = future(nxt, t + FIVE)
    two, changed2 = future(later, t + 2*FIVE)
    result = {"asof_ms": t, "generated_ms": g, "session": rec["session"], "trend_15m": obs.get("trend_15m"),
              "symbol": symbol, "asset_type": obs["asset_type"], "tick_size": tick,
              "latency_ms": g - t, "seconds_status": rec["seconds_status"], "micro_status": obs.get("micro_status"),
              "has_next_seconds": bool(one), "has_full_horizon": bool(one and two), "sides": {}}
    for side, name in ((1, "long"), (-1, "short")):
        q = obs.get("sides", {}).get(name) or {}
        if not q.get("eligible_base"):
            continue
        level = _price(q["quote"], tick)
        pos = 3 if side == 1 else 2
        def offset(px):
            return side * (_price(px, tick) - level)
        def hit(through):
            return next((r[0] for r in one if r[5] > 0 and offset(r[pos]) <= -through), None)
        first, crossed = hit(0), hit(1)
        row = {"quote": q["quote"], "quote_ticks": level, "tick_bp": 10_000 / level,
               "countertrend": q.get("countertrend"),
               "first_touch_ms": first, "crossed_ms": crossed,
               "touch_timing": _when(first,g) if one else "unknown",
               "crossing_timing": _when(crossed,g) if one else "unknown",
               **{k:v for k,v in q.items() if k.startswith("eligible_")}}
        result["sides"][name] = row
        # Use only windows with full coverage for *every* potential crossing.
        # Ignore historical and ambiguous first touches, even after a later recross.
        if g >= t+FIVE:
            row["status"] = "expired"
        elif changed1:
            row["status"] = "tick_changed"
        elif not one:
            row["status"] = "missing_next_seconds"
        elif first is not None and first <= g:
            row["status"] = row["touch_timing"]
        elif crossed is None:
            row["status"] = "no_cross"
        elif changed2:
            row["status"] = "tick_changed"
        elif not two:
            row["status"] = "missing_followup"
        else:
            window = [r for r in one+two if crossed <= r[0] < crossed+FIVE and r[5] > 0]
            change = offset(window[-1][4])
            adverse = -min(offset(r[pos]) for r in window)
            gross = 10_000 * change / level
            row.update(status="price_mark", mark_ms=crossed+FIVE, last_trade_second_ms=window[-1][0],
                       gross_ticks=change, adverse_ticks=adverse,
                       gross_bp=gross, after_7bp=gross-7, after_10bp=gross-10,
                       adverse_bp=10_000 * adverse / level)
            row["protection_sim"] = _protected_mark(obs, side, level, window)
    return result


def _single_symbol(items, *, nested=False):
    symbol, previous = None, -1
    for r in items:
        s = (r["observation"] if nested else r)["symbol"]
        if s not in SYMBOLS or (symbol is not None and s != symbol) or previous >= r["asof_ms"]:
            raise ValueError("expected ordered records for one instrument")
        symbol, previous = s, r["asof_ms"]
        yield r


def followups(records):
    """Consume ordered rows for one instrument. Future marks require matching tick sizes."""
    stream = chain(_single_symbol(records, nested=True), [None, None])
    current, nxt = next(stream), next(stream)
    for later in stream:
        yield _forward(current, nxt, later)
        current, nxt = nxt, later


def summarize(items):
    """Summarize diagnostic price changes, counting observations and sides separately."""
    by_tick = {}
    previous = first = symbol = None
    gaps = 0
    for item in _single_symbol(items):
        t = item["asof_ms"]
        if first is None:
            first, symbol = t, item["symbol"]
        sessions = by_tick.setdefault(item["tick_size"], {})
        if previous is not None:
            gaps += (t - previous) // FIVE - 1
        previous = t
        s = sessions.setdefault(item["session"], {"anchors": 0, "seconds_complete": 0,
                                                   "latency_ms_sum": 0, "models": {}})
        s["anchors"] += 1
        s["seconds_complete"] += item["seconds_status"] == "complete"
        s["latency_ms_sum"] += item["latency_ms"]
        for model in MODELS:
            m = s["models"].setdefault(model, {"unavailable_anchors": 0, "no_signal_anchors": 0,
                                               "candidate_sides": 0, "crossed_after_generation_sides": 0,
                                               "statuses": Counter(), "gross_bp_sum": 0.0,
                                               "protection_sim": {"exits": Counter(), "n": 0, "gross_bp_sum": 0.0,
                                                                  "wins_after_7bp": 0, "wins_after_10bp": 0}})
            tf = model.split("_")[-1]
            if model != "base" and (item.get("micro_status") or {}).get(tf) != "ok":
                m["unavailable_anchors"] += 1
                continue
            sides = [r for r in item["sides"].values() if r.get("eligible_" + model)]
            m["no_signal_anchors"] += not sides
            m["candidate_sides"] += len(sides)
            for r in sides:
                m["statuses"][r["status"]] += 1
                m["crossed_after_generation_sides"] += (
                    r.get("touch_timing") == r.get("crossing_timing") == "after_generation")
                if r["status"] == "price_mark":
                    m["gross_bp_sum"] += r["gross_bp"]
                    sim = m["protection_sim"]
                    mark = r.get("protection_sim", {})
                    sim["exits"][mark.get("exit_reason", "unavailable")] += 1
                    if "gross_bp" in mark:
                        sim["n"] += 1
                        sim["gross_bp_sum"] += mark["gross_bp"]
                        for fee in (7, 10):
                            sim[f"wins_after_{fee}bp"] += mark["gross_bp"] > fee
    for s in chain.from_iterable(sessions.values() for sessions in by_tick.values()):
        s["mean_latency_ms"] = s.pop("latency_ms_sum") / s["anchors"]
        for m in s["models"].values():
            n, total = m["statuses"]["price_mark"], m.pop("gross_bp_sum")
            m["marked_sides"] = n
            sim = m["protection_sim"]
            sim_total = sim.pop("gross_bp_sum")
            for fee in (0, 7, 10):
                m[f"mean_after_{fee}bp"] = total / n - fee if n else None
                sim[f"mean_after_{fee}bp"] = sim_total / sim["n"] - fee if sim["n"] else None
    return {"symbol": symbol, "first_asof_ms": first, "last_asof_ms": previous,
            "missing_anchors_between_first_and_last": gaps, "by_tick_and_session": by_tick}


def main(argv=None):
    def full_id(token):
        token = token.upper()
        return token if token.endswith("-USDT-SWAP") else token + "-USDT-SWAP"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--symbol", type=full_id, choices=SYMBOLS, help="one base or full contract ID")
    parser.add_argument("--since-ms", type=int, default=0)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--raw", action="store_true", help="captured inputs, one JSON per anchor")
    view.add_argument("--detail", action="store_true", help="forward diagnostics, one JSON per anchor")
    args = parser.parse_args(argv)
    symbols = [args.symbol] if args.symbol else SYMBOLS
    if not any(journal_path(args.directory, s).is_file() for s in symbols):
        parser.error("journal not found")
    summary = {}
    for symbol in symbols:
        db = journal_path(args.directory, symbol)
        records = read_observations(args.directory, symbol, since_ms=args.since_ms)
        if args.raw or args.detail:
            for item in records if args.raw else followups(records):
                print(json.dumps(item, separators=(",", ":")))
        else:
            summary[symbol] = dict(summarize(followups(records)), symbol=symbol,
                                   asset_type=instrument(symbol)["asset_type"],
                                   db_bytes=db.stat().st_size if db.is_file() else None)
    if summary:
        print(json.dumps({"measure": "5m price change after a one-tick crossing, excluding early or uncertain touches",
                          "instruments": summary}, indent=2))


if __name__ == "__main__":
    main()
