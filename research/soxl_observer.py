"""Manual-only SOXL observer; never called by the live scheduler.

In the repository's headless PA environment call
observe_soxl(frame, checkpoint, tick=0.01, entries_allowed=allowed)
with the existing closed 5m frame, same-time structure checkpoint and
original range-session permission. See tests/test_soxl_observer.py for
a runnable example using the included historical file. No checkpoint write.
"""
import math

import brooks_rules


def observe_soxl(frame, structure, *, tick, entries_allowed):
    """Return research prices only, at most one edge per eligible direction."""
    if frame.symbol not in ("SOXL", "SOXL-USDT-SWAP") or frame.timeframe != "5m":
        raise ValueError("Expected SOXL 5m")
    if isinstance(tick, bool) or not math.isfinite(tick) or tick <= 0:
        raise ValueError("Expected a positive finite tick")
    bars = frame.bars
    if not bars or not all(b.closed is True for b in bars):
        raise ValueError("Expected closed bars")
    if any(a.ts_open - b.ts_open != 300_000 for a, b in zip(bars, bars[1:])):
        raise ValueError("Expected consecutive 5m bars, newest first")
    result = {"outcome": "observe", "symbol": "SOXL", "timeframe": "5m",
              "last_ts": bars[0].ts_open, "box_id": None, "quotes": {}}
    if entries_allowed is not True:
        return dict(result, reason="outside_session")
    if (not isinstance(structure, dict) or not structure.get("id")
            or structure.get("status") != "confirmed" or structure.get("last_ts") != bars[0].ts_open):
        return dict(result, reason="waiting_for_structure")

    result["box_id"] = structure["id"]
    decision = brooks_rules.decide_range(frame, tick=tick, structure=structure)
    if decision["outcome"] == "trade":
        for side, plans in decision["plans"].items():
            for p in plans:
                if p["range_tier"] == "edge":
                    result["quotes"][side] = {
                        "entry": p["entry_price"], "stop": p["stop_loss_price"],
                        "targets": [p[k] for k in ("take_profit_price", "take_profit_price_2",
                                                   "take_profit_price_3") if p.get(k) is not None],
                    }
    result["reason"] = "edge" if result["quotes"] else "no_edge"
    return result
