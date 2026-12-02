"""Offline integration and durability tests for the opt-in structure runner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import math
import sqlite3
from threading import Barrier

import pytest

from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
import pa_rules_run as runner
import range_structure_store as store
from range_structure import update_structure


BASE = 1_700_000_100_000
STEP = 300_000


def frame(indices, symbol="BTC", timeframe="5m", step=STEP):
    bars = []
    for seq, i in enumerate(reversed(list(indices)), 1):
        close = 100 + (0, 2, 4, 2, 0, -2, -4, -2)[i % 8]
        bars.append(KlineBar(seq, BASE + step * i, close, close + 1, close - 1, close, 10))
    # Distinguish the prewarmed source indicators from a recomputation.
    bundle = IndicatorBundle((123.,) * len(bars), (3.,) * len(bars))
    return KlineFrame(symbol, timeframe, tuple(bars), bundle, int(bars[0].ts_open + step))


def decide(snapshot, tick, *, structure):
    return {"outcome": "wait", "plans": {}, "structure": structure,
            "seen": [bar.ts_open for bar in snapshot.bars], "ema": snapshot.indicators.ema20[0]}


def evaluate(db, snapshot, fn=decide, now_ms=None):
    return store.evaluate(db, snapshot, .01, fn,
                          now_ms=snapshot.snapshot_ts_local_ms if now_ms is None else now_ms)


def rows(db):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT symbol,timeframe,last_ts,segment_start,state FROM range_checkpoints "
                            "ORDER BY symbol,timeframe").fetchall()


def test_restart_and_retry_equal_unbounded_replay_and_keep_prewarmed_indicators(tmp_path):
    db = tmp_path / "nested" / "state.sqlite3"
    history = frame(range(330))
    for stop in (160, 161, 270, 330):
        snapshot = frame(range(max(0, stop - 160), stop))
        out = evaluate(db, snapshot)
        assert out["ema"] == 123.
    assert out["structure"] == update_structure(None, reversed(history.bars), tick=.01)
    before_retry = rows(db)
    assert evaluate(db, snapshot) == out
    assert rows(db) == before_retry
    assert len(before_retry) == 1
    assert json.loads(before_retry[0][4]) == out["structure"]


def test_state_isolated_by_instrument_and_timeframe(tmp_path):
    db = tmp_path / "state.db"
    for sample in (frame([0]), frame([0, 1], "BTC-USDT"), frame([0, 1], "ETH"),
                   frame([0, 1], "BTC", "15m", 3 * STEP)):
        evaluate(db, sample)
    assert [record[:3] for record in rows(db)] == [
        ("BTC-USDT-SWAP", "15m", BASE + 3 * STEP), ("BTC-USDT-SWAP", "5m", BASE + STEP),
        ("ETH-USDT-SWAP", "5m", BASE + STEP)]


@pytest.mark.parametrize("overlap", [True, False])
def test_recovery_starts_after_missing_bars_and_discards_pre_gap_indicators(tmp_path, overlap):
    db = tmp_path / "state.db"
    evaluate(db, frame(range(30)))
    indices = [27, 28, 29, 40, 41, 42] if overlap else [40, 41, 42]
    restarted = evaluate(db, frame(indices))
    clean_segment = frame([40, 41, 42])
    assert restarted["structure"] == update_structure(None, reversed(clean_segment.bars), tick=.01)
    assert restarted["seen"] == [bar.ts_open for bar in clean_segment.bars]
    assert math.isnan(restarted["ema"])
    assert restarted["structure_recovery"] == {"reason": "missing_bars", "before_gap_ts": BASE + 29 * STEP,
                                               "segment_start_ts": BASE + 40 * STEP, "missing_bars": 10}
    # Later backfill must not reinsert the pre-gap bars into the active segment.
    backfilled = evaluate(db, frame(range(45)))
    assert backfilled["seen"][-1] == BASE + 40 * STEP
    assert backfilled["structure_recovery"] == restarted["structure_recovery"]
    assert math.isnan(backfilled["ema"])


def test_older_stale_forming_and_revised_snapshots_yield_no_plans(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    current = frame(range(6))
    monkeypatch.setattr(runner.brooks_rules, "decide_range", decide)
    def run(sample, now):
        return runner.run_range(["BTC:0.01"], fetch=lambda *_: sample, range_mode="structure",
                                state_db=db, now_ms=now)[0]
    assert run(current, current.snapshot_ts_local_ms)["structure"]["last_ts"] == BASE + 5 * STEP
    checkpoint = rows(db)
    older = frame(range(5))
    revised = replace(current, bars=(replace(current.bars[0], volume=11), *current.bars[1:]))
    forming = replace(current, bars=(replace(current.bars[0], closed=False), *current.bars[1:]))
    inverted = replace(current, bars=tuple(reversed(current.bars)))
    duplicated = replace(current, bars=(current.bars[0], *current.bars))
    for sample, clock in [(older, older.snapshot_ts_local_ms), (current, current.snapshot_ts_local_ms + STEP),
                          (current, current.snapshot_ts_local_ms - 1), (forming, current.snapshot_ts_local_ms),
                          (inverted, current.snapshot_ts_local_ms), (duplicated, current.snapshot_ts_local_ms),
                          (revised, current.snapshot_ts_local_ms)]:
        result = run(sample, clock)
        assert result["outcome"] == "wait" and result["plans"] == {}
        assert rows(db) == checkpoint
    assert run(older, older.snapshot_ts_local_ms)["checkpoint_ts"] == current.bars[0].ts_open


def test_failure_rolls_back_before_retry(tmp_path):
    db = tmp_path / "state.db"
    evaluate(db, frame(range(20)))
    before = rows(db)
    snapshot = frame(range(30))
    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate(db, snapshot, interrupted)
    assert rows(db) == before
    assert evaluate(db, snapshot)["structure"] == update_structure(None, reversed(snapshot.bars), tick=.01)


def test_live_clock_crossing_close_during_evaluation_preserves_checkpoint(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    evaluate(db, frame(range(4)))
    prior = rows(db)
    sample = frame(range(5))
    close = sample.snapshot_ts_local_ms
    clock = iter([(close + 1) / 1000, (close + STEP) / 1000])
    monkeypatch.setattr(store.time, "time", lambda: next(clock))
    with pytest.raises(store.SnapshotUnavailable):
        store.evaluate(db, sample, .01, decide)
    assert rows(db) == prior


def test_fresh_but_misaligned_single_bar_cannot_advance_state(tmp_path):
    db = tmp_path / "state.db"
    evaluate(db, frame([0]))
    prior = rows(db)
    sample = frame([1])
    shifted = replace(sample, bars=(replace(sample.bars[0], ts_open=BASE + STEP // 2),))
    with pytest.raises(store.SnapshotUnavailable):
        evaluate(db, shifted, now_ms=BASE + STEP + STEP // 2)
    assert rows(db) == prior


def test_concurrent_writers_cannot_overwrite_newer_checkpoint(tmp_path):
    db = tmp_path / "state.db"
    evaluate(db, frame(range(20)))
    gate = Barrier(4)
    def run(stop):
        gate.wait(timeout=10)
        try:
            evaluate(db, frame(range(stop)))
        except store.SnapshotUnavailable:
            pass  # A newer worker acquired its transaction first.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, (40, 30, 50, 50)))
    record, = rows(db)
    latest = frame(range(50))
    assert record[2] == latest.bars[0].ts_open
    assert json.loads(record[4]) == update_structure(None, reversed(latest.bars), tick=.01)


def test_fetch_accepts_one_confirmed_bar_and_ignores_exchange_unconfirmed(tmp_path, monkeypatch):
    from pa_agent.data import okx_source
    known = frame(range(3)).bars
    requested = []
    class Source:
        def connect(self): pass
        def disconnect(self): pass
        def subscribe(self, *_): pass
        def latest_snapshot(self, count):
            requested.append(count)
            return [replace(known[0], closed=False), known[1], replace(known[2], closed=False)]
    monkeypatch.setattr(okx_source, "OKXSource", Source)
    sample = store.fetch_confirmed_frame("BTC", "5m", 160)
    assert requested == [220]
    assert [bar.ts_open for bar in sample.bars] == [known[1].ts_open]
    assert evaluate(tmp_path / "state.db", sample, now_ms=known[1].ts_open + STEP)["structure"]["last_ts"] == known[1].ts_open


@pytest.mark.parametrize(("environment", "explicit", "expected"), [
    (None, None, "structure"), ("fixed60", None, "fixed60"), ("structure", None, "structure"),
    ("structure", "fixed60", "fixed60"), ("fixed60", "structure", "structure")])
def test_cli_mode_precedence_and_isolated_state(tmp_path, monkeypatch, environment, explicit, expected):
    sample = frame(range(160))
    db = tmp_path / "isolated.sqlite"
    if environment is None:
        monkeypatch.delenv("PA_RANGE_MODE", raising=False)
    else:
        monkeypatch.setenv("PA_RANGE_MODE", environment)
    monkeypatch.setenv("PA_RANGE_STATE_DB", str(db))
    monkeypatch.setattr(store.time, "time", lambda: sample.snapshot_ts_local_ms / 1000)
    monkeypatch.setattr(store, "fetch_confirmed_frame", lambda *_: sample)
    monkeypatch.setattr(runner.pa_headless_run, "fetch_frame", lambda *_: (sample, None))
    monkeypatch.setattr(runner.brooks_rules, "decide_range", lambda *_, structure=None: {
        "outcome": "wait", "plans": {}, "used_state": structure is not None})
    output = tmp_path / "rules.json"
    args = ["--range", "--timeframe", "5m", "--out", str(output), "BTC:0.01"]
    if explicit:
        args.extend(["--range-mode", explicit])
    assert runner.main(args) == 0
    result, = json.loads(output.read_text(encoding="utf-8"))
    assert result["used_state"] == (expected == "structure")
    assert db.exists() == (expected == "structure")
    assert ("range_mode" in result) == (expected == "structure")


def test_observe_only_accumulates_then_trading_resumes_on_identical_bar(tmp_path, monkeypatch):
    db = tmp_path / "observe.db"
    output = tmp_path / "observe.json"
    sample = frame(range(49))
    monkeypatch.delenv("PA_RANGE_MODE", raising=False)
    monkeypatch.setenv("PA_RANGE_STATE_DB", str(db))
    monkeypatch.setattr(store.time, "time", lambda: sample.snapshot_ts_local_ms / 1000)
    monkeypatch.setattr(store, "fetch_confirmed_frame", lambda *_: sample)
    def forbidden(*args, **kwargs):
        pytest.fail("observe-only must not calculate a trading plan")
    monkeypatch.setattr(runner.brooks_rules, "decide_range", forbidden)
    assert runner.main(["--range", "--range-mode", "structure", "--timeframe", "5m",
                        "--range-observe-only", "--out", str(output), "BTC:.01"]) == 0
    observation, = json.loads(output.read_text(encoding="utf-8"))
    assert (observation["outcome"], observation["plan"], observation["plans"]) == ("observe", None, {})
    before = rows(db)
    assert observation["range"]["last_ts"] == before[0][2] == sample.bars[0].ts_open
    monkeypatch.setattr(runner.brooks_rules, "decide_range", decide)
    result, = runner.run_range(["BTC:.01"], fetch=lambda *_: sample, state_db=db)
    assert result["structure"]["last_ts"] == before[0][2]
    assert result["range_mode"] == "structure"
    assert rows(db) == before


@pytest.mark.parametrize("flags", [[], ["--range", "--range-mode", "fixed60"]])
def test_observe_only_requires_structure(tmp_path, monkeypatch, flags):
    monkeypatch.delenv("PA_RANGE_MODE", raising=False)
    with pytest.raises(SystemExit) as error:
        runner.main(["--range-observe-only", "--out", str(tmp_path / "none.json"), "BTC", *flags])
    assert error.value.code == 2
