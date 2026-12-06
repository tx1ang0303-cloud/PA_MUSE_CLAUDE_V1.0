"""An aggregate snapshot of the public range journals. No broker or collector calls."""
from __future__ import annotations

import json
from time import monotonic
from pathlib import Path

from . import range_mtf_journal as journal
from .range_mtf_pool import SYMBOLS, instrument

# Each mark requires two subsequent journal rows. Give the second collector one
# complete five-minute slot to finish before classifying missing follow-ups.
LAG_MS = 3 * journal.FIVE
MAX_WINDOW_MS = 24 * 3_600_000
BUDGET_SECONDS = 30


def _scheduler(directory, now_ms):
    try:
        with (directory / "scheduler_status.json").open(encoding="utf-8") as f:
            data = json.loads(f.read(2048))
        state, start, finish = (data[k] for k in ("state", "started_ms", "finished_ms"))
        if (state in ("running", "ok", "partial", "timeout", "error")
                and type(start) is int and 0 < start <= now_ms
                and ((state == "running" and finish is None)
                     or (type(finish) is int and start <= finish <= now_ms))):
            return dict(state=state, started_ms=start, finished_ms=finish)
    except FileNotFoundError:
        return {"state": "missing"}
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return {"state": "unknown"}


def _symbol(directory, symbol, since_ms, now_ms, deadline):
    counts = dict(observed_anchors=0, seconds_complete=0, trend_known=0,
                  first_observed_ms=None, last_observed_ms=None, max_latency_ms=None)
    slots = now_ms // journal.FIVE - since_ms // journal.FIVE
    path = journal.journal_path(directory, symbol)
    size = path.stat().st_size if path.is_file() else None

    def records():
        for r in journal.read_observations(directory, symbol, since_ms=since_ms-LAG_MS+1,
                                           until_ms=now_ms+1):
            if monotonic() >= deadline:
                raise TimeoutError
            t = r["asof_ms"]
            if r["generated_ms"] > now_ms:
                continue
            if r["session"] not in ("regular", "extended", "closed", "crypto_24h", "unknown"):
                raise ValueError("unexpected session")
            if t > since_ms:
                counts["observed_anchors"] += 1
                counts["seconds_complete"] += bool(r["seconds"])
                counts["trend_known"] += r["observation"].get("trend_15m") in ("up", "down", "neutral")
                counts["first_observed_ms"] = counts["first_observed_ms"] or t
                counts["last_observed_ms"] = t
                counts["max_latency_ms"] = max(counts["max_latency_ms"] or 0, r["generated_ms"] - t)
            yield r

    mature = journal.summarize(r for r in journal.followups(records()) if r["asof_ms"] <= now_ms-LAG_MS)
    mature.pop("symbol")
    observed = counts["observed_anchors"]
    counts["unrecorded_grid_slots"] = slots - observed
    status = "observed" if observed else "no_database" if size is None else "empty_window"
    return dict(status=status, db_bytes=size, collection=counts, mature=mature)


def report(directory: Path, *, since_ms: int, now_ms: int):
    """Stream up to 24 hours per contract, isolating absent or unreadable journals."""
    since_ms = max(now_ms-MAX_WINDOW_MS, min(since_ms, now_ms))
    deadline = monotonic() + BUDGET_SECONDS
    instruments = {}
    for symbol in SYMBOLS:
        try:
            if monotonic() >= deadline:
                raise TimeoutError
            row = _symbol(directory, symbol, since_ms, now_ms, deadline)
        except TimeoutError:
            row = dict(status="time_limit", collection=None, mature=None)
        except Exception:
            # A broken journal must not affect other contracts or expose paths and errors.
            row = dict(status="read_error", collection=None, mature=None)
        instruments[symbol] = dict(asset_type=instrument(symbol)["asset_type"], **row)
    return dict(
        schema=1, mode="research_only", scheduler=_scheduler(directory, now_ms),
        collection_window=dict(since_ms_exclusive=since_ms, until_ms_inclusive=now_ms),
        mature_window=dict(since_ms_exclusive=since_ms-LAG_MS, until_ms_inclusive=now_ms-LAG_MS),
        notes=[
            "Collection counts use every UTC 5m boundary including closures and pauses. "
            "An unrecorded slot gives no evidence about its cause.",
            "Mature statistics use a window shifted back 15 minutes to allow collection of both follow-ups.",
            "A mark measures 300s from a traded crossing after publication. Models overlap. "
            "7 and 10 bp are assumed round-trip fees. Queue position, slippage and funding are unmodeled. "
            "No orders, fills or realized returns are measured.",
            "protection_sim is hypothetical. The stop is one tick beyond the anchor "
            "and the target is one tick inside its opposite edge. Use the adverse extreme "
            "of the stop second, including on ties. Require a trade through the target "
            "after the entry second. Unresolved exits use the 300s mark.",
        ],
        instruments=instruments,
    )
