"""Offline regression checks for the two crypto trend routes."""
from types import SimpleNamespace
from threading import Barrier, Lock

import pytest

import auto_trade_cycle as cycle
import pa_rules_run as runner
from pa_agent.data.base import KlineBar
from pa_agent.data import bar_close_wait


ROUTES = (dict(timeframe="4h", early_timeframe="1h"), dict(timeframe="1h", early_timeframe="15m"))


@pytest.fixture
def feed(monkeypatch):
    state = SimpleNamespace(calls=[], now=1_728_000_000, once=None)
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    clock = SimpleNamespace(time=lambda: state.now)
    monkeypatch.setattr(runner, "time", clock)
    monkeypatch.setattr(bar_close_wait, "time", clock)

    def raw(sym, tf, n, source):
        state.calls.append((sym, tf, n))
        if state.once and sym == "BTC":
            action, state.once = state.once, None
            if action == "cross":
                state.now += 900
            if action == "fail":
                raise RuntimeError("offline test failure")
            if action == "short":
                n = 50
        step = {"4h": 14400, "1h": 3600, "15m": 900, "1d": 86400}[tf]
        anchor = state.now // step * step
        base = sum(map(ord, sym)) + step / 1000
        out = []
        for i in range(n):
            value = base + ((anchor-1_728_000_000)/step - i) / 10 if i else 9999
            out.append(KlineBar(seq=i+1, ts_open=(anchor-step*i)*1000, open=value-0.1, high=value+0.2,
                                low=value-0.2, close=value, volume=1, closed=(i > 0)))
        return out

    monkeypatch.setattr(runner.pa_headless_run, "fetch_raw", raw)
    return state


def decisions(scan):
    return [[{k: v for k, v in row.items() if k not in {"elapsed_s", "decided_at"}}
             for row in route] for route in scan]


def test_same_core_decisions_fewer_reads_and_no_cross_round_cache(feed):
    core = [f"{s['symbol']}:{s['tick_sz']}" for s in cycle._CORE_CRYPTO]
    old_pool = core + [f"{sym}:0.001" for sym in cycle.EXTRA_CRYPTO[:15]]
    reference = [runner.run(old_pool, **route)[:len(core)] for route in ROUTES]
    assert len(feed.calls) == len(old_pool) * 7  # (3 + 4) complete snapshots per symbol, prior to this change
    assert all(row["outcome"] != "error" for route in reference for row in route)
    for _ in range(2):
        feed.calls.clear()
        paired = runner.run_pair(core, *ROUTES)
        assert decisions(reference) == decisions(paired)
        assert len(feed.calls) == len(core) * 4
        assert {(s, tf) for s, tf, _ in feed.calls} == {
            (s.split(":")[0], tf) for s in core for tf in ("4h", "1h", "15m", "1d")}


@pytest.mark.parametrize("action", ("short", "fail"))
def test_incomplete_fetch_refetches_for_second_route(feed, action):
    feed.once = action
    first, second = runner.run_pair(["BTC:0.1", "ETH:0.1"], *ROUTES)
    assert first[0]["outcome"] == "error"
    assert all(r["outcome"] != "error" for r in [first[1], *second])
    assert [n for s, tf, n in feed.calls if (s, tf) == ("BTC", "4h")] == [160, 40]


def test_both_symbols_and_routes_share_one_closed_boundary(feed, monkeypatch):
    symbols = ["BTC:0.1", "ETH:0.1"]
    feed.now -= 1  # next second closes all four periods in this fixture
    def decide(frame, tick, early_frame, **params):
        return {"outcome": "wait", "early_ts": early_frame.bars[0].ts_open, "ma": params}
    monkeypatch.setattr(runner.brooks_rules, "decide", decide)
    before = decisions(runner.run_pair(symbols, *ROUTES))
    assert all(d["outcome"] == "wait" for route in before for d in route)
    feed.once = "cross"
    crossed = decisions(runner.run_pair(symbols, *ROUTES))
    assert crossed == before
    assert decisions(runner.run_pair(symbols, *ROUTES)) != before


def test_stale_or_unconfirmed_bar_isolated_to_affected_route(feed, monkeypatch):
    raw = runner.pa_headless_run.fetch_raw
    def unavailable(sym, tf, n, source):
        bars = raw(sym, tf, n, source)
        if sym == "BTC" and tf == "15m":
            # first returned kline is the forming bar, second awaits OKX confirmation
            bars[1] = SimpleNamespace(ts_open=bars[1].ts_open, closed=False)
        return bars
    monkeypatch.setattr(runner.pa_headless_run, "fetch_raw", unavailable)
    first, second = runner.run_pair(["BTC:0.1", "ETH:0.1"], *ROUTES)
    assert all(r["outcome"] != "error" for r in [*first, second[1]])
    assert second[0]["outcome"] == "error" and not second[0]["plan"]
    assert "尚未确认" in second[0]["reason"]


def test_full_immutable_one_hour_frame_built_once_per_symbol_and_batch(feed, monkeypatch):
    calls = []
    fetch = runner.pa_headless_run.fetch_frame
    def observe(sym, tf, *args, **kwargs):
        calls.append((sym, tf))
        return fetch(sym, tf, *args, **kwargs)
    monkeypatch.setattr(runner.pa_headless_run, "fetch_frame", observe)
    for _ in range(2):
        calls.clear()
        runner.run_pair(["BTC:0.1", "ETH:0.1"], *ROUTES)
        assert len(calls) == 6
        assert set(calls) == {(s, tf) for s in ("BTC", "ETH") for tf in ("4h", "1h", "15m")}


@pytest.mark.parametrize("workers,expected", (("2", 2), ("1", 1), ("999", 1)))
def test_bounded_parallel_public_reads_preserve_order_and_count(feed, monkeypatch, workers, expected):
    monkeypatch.setenv("PA_TREND_READ_WORKERS", workers)
    syms = ["ETH:0.1", "SOL:0.1", "BTC:0.1", "LINK:0.01"]
    active = peak = 0
    sync, lock = Barrier(expected), Lock()
    raw = runner.pa_headless_run.fetch_raw
    def observed(sym, tf, n, source):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if tf == "4h":
                sync.wait(timeout=5)
            return raw(sym, tf, n, source)
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(runner.pa_headless_run, "fetch_raw", observed)
    for route in runner.run_pair(syms, *ROUTES):
        assert [r["symbol"] for r in route] == [s.split(":")[0] for s in syms]
        assert all(r["outcome"] != "error" for r in route)
    assert peak == expected
    assert len(feed.calls) == len(syms) * 4


def test_scheduler_prescreens_only_active_but_keeps_inactive_in_protection_pool(feed, monkeypatch, tmp_path):
    extra = dict(cycle._CORE_CRYPTO[0], symbol="ARB", inst="ARB-USDT-SWAP", active=False)
    pool = list(cycle._CORE_CRYPTO) + [extra]
    monkeypatch.setattr(cycle, "POOL_CRYPTO", pool)
    monkeypatch.setattr(cycle, "POOL", cycle.POOL_STOCKS + pool)
    monkeypatch.setattr(cycle, "POOL_BY_SYMBOL", {r["symbol"]: r for r in cycle.POOL})
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "log")
    monkeypatch.setattr(cycle, "RULES_SHADOW_LOG", tmp_path / "shadow.jsonl")
    attempted, processes = [], []

    def prescreen(rows):
        attempted.extend(rows)
        return rows[:2]  # preserve order and all existing prescreen exclusions

    def invoke(cmd, timeout):
        processes.append(cmd)
        return SimpleNamespace(returncode=runner.main(cmd[2:]))

    monkeypatch.setattr(cycle, "symbols_for_pa", prescreen)
    monkeypatch.setattr(cycle, "run", invoke)
    got = cycle.run_rules_shadow([], ["crypto"])
    assert attempted == cycle._CORE_CRYPTO
    assert cycle.POOL_BY_SYMBOL["ARB"] is extra and extra in cycle.POOL and extra in cycle.POOL_CRYPTO
    assert len(processes) == 1
    assert len(feed.calls) == 8
    assert [(r["system"], r["symbol"], r["timeframe"], r["early_timeframe"]) for r in got] == [
        (name, s["symbol"], tf, early)
        for name, tf, early in [("crypto4h", "4h", "1h"), ("crypto", "1h", "15m")] for s in attempted[:2]]
    assert {p.name for p in (tmp_path / "rules_out").iterdir()} == {"crypto4h.json", "crypto.json"}
    # Old outputs remain on disk. Never read them after an unsuccessful child invocation.
    monkeypatch.setattr(cycle, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="error"))
    assert cycle.run_rules_shadow([], ["crypto"]) == []
