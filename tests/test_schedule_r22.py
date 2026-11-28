"""2026-11-29 r2.2（用户选方案 A）：币全天、股票美股时段、统一 15m、预筛省 token、并行跑 PA。"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle


def _forbidden(name):
    def _fail(*args, **kwargs):
        raise AssertionError(f"测试里意外调用了 {name}")
    return _fail


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "SELECTION_FILE", tmp_path / "selection.json")
    monkeypatch.setattr(cycle, "TRADE_JOURNAL", tmp_path / "trade_journal.jsonl")
    monkeypatch.setattr(cycle, "TIER2B_SHADOW_LOG", tmp_path / "tier2b_shadow.jsonl")
    monkeypatch.setattr(cycle, "okx_json", _forbidden("okx_json"))
    return tmp_path


def _log(tmp_path):
    p = tmp_path / "auto_trade.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def U(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


def test_all_timeframes_are_15m():
    assert cycle.TIMEFRAME_STOCKS == cycle.TIMEFRAME_CRYPTO == "15m"
    assert cycle.timeframe_for(cycle.POOL_BY_SYMBOL["SOXL"]) == "15m"
    assert cycle.timeframe_for(cycle.POOL_BY_SYMBOL["BTC"]) == "15m"


def test_active_modes_option_a():
    assert cycle.CRYPTO_ALL_DAY is True
    # 2026-11-30 周一 10:00 美东（美股盘中）：股票和币一起跑
    assert cycle.active_modes(U(2026, 11, 30, 15, 0)) == ["stocks", "crypto"]
    # 周一 22:00 美东（北京周二 11:00，盘后）：只跑币
    assert cycle.active_modes(U(2026, 12, 1, 3, 0)) == ["crypto"]
    # 周六 北京 11:00（以前是“周末白天不交易”）：现在币照常跑
    assert cycle.active_modes(U(2026, 11, 28, 3, 0)) == ["crypto"]
    assert cycle.trading_mode(U(2026, 11, 30, 15, 0)) == "stocks"
    assert cycle.trading_mode(U(2026, 12, 1, 3, 0)) == "crypto"


def test_active_modes_old_schedule_when_crypto_all_day_off(monkeypatch):
    monkeypatch.setattr(cycle, "CRYPTO_ALL_DAY", False)
    assert cycle.active_modes(U(2026, 11, 28, 3, 0)) == []            # 周末白天：只防护
    assert cycle.active_modes(U(2026, 11, 28, 12, 0)) == ["crypto"]   # 周末北京 20:00
    assert cycle.active_modes(U(2026, 11, 30, 15, 0)) == ["stocks"]   # 美股盘中
    assert cycle.trading_mode(U(2026, 11, 28, 3, 0)) == "off"


def test_symbols_for_pa_filters(monkeypatch, sandbox):
    syms = [cycle.POOL_BY_SYMBOL[n] for n in ("BTC", "ETH", "SOL", "SOXL")]
    losses = {"BTC-USDT-SWAP": 0, "ETH-USDT-SWAP": 2, "SOL-USDT-SWAP": 0, "SOXL-USDT-SWAP": None}
    atr = {"BTC-USDT-SWAP": 0.001, "SOL-USDT-SWAP": None}
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst: losses[inst])
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: atr.get(inst, 0.004))
    todo = cycle.symbols_for_pa(syms)
    # BTC 波动太小、ETH 连亏暂停、SOXL 亏损查询失败 → 只剩 SOL（ATR 取不到时不拦）
    assert [s["symbol"] for s in todo] == ["SOL"]
    text = _log(sandbox)
    assert "低于 0.15%" in text and "暂停开新仓" in text and "查询失败" in text


class FakePopen:
    active = 0
    max_active = 0
    started: list = []

    def __init__(self, cmd, stdout=None, stderr=None, text=None, cwd=None):
        self.cmd = cmd
        self.symbol = cmd[2]
        self.returncode = None
        self._killed = False
        FakePopen.started.append(self.symbol)
        FakePopen.active += 1
        FakePopen.max_active = max(FakePopen.max_active, FakePopen.active)

    def communicate(self, timeout=None):
        if self.symbol == "SLOW" and not self._killed:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        FakePopen.active -= 1
        self.returncode = -9 if self._killed else 0
        return ("ok-" + self.symbol, "")

    def kill(self):
        self._killed = True


def test_run_pa_parallel_batches_and_timeout(monkeypatch, sandbox):
    FakePopen.active = FakePopen.max_active = 0
    FakePopen.started = []
    monkeypatch.setattr(cycle.subprocess, "Popen", FakePopen)
    syms = [{"symbol": n, "inst": f"{n}-USDT-SWAP"} for n in ("A", "B", "SLOW", "D")]
    res = cycle.run_pa_parallel(syms, max_parallel=3, timeout=5)
    assert FakePopen.max_active == 3                    # 一批最多 3 个
    assert FakePopen.started == ["A", "B", "SLOW", "D"]
    assert res["A"].returncode == 0 and res["A"].stdout == "ok-A"
    assert res["D"].returncode == 0
    assert res["SLOW"].returncode == -9 and "超时" in res["SLOW"].stderr
    assert FakePopen.active == 0                        # 全部子进程都已回收


def test_trade_one_uses_given_pa_result(monkeypatch, sandbox):
    out = sandbox / "headless_out_btc_live"
    out.mkdir(parents=True)
    (out / "decision_summary.json").write_text(json.dumps(
        {"stage2_terminal": {"outcome": "wait"},
         "stage2_decision": {"order_type": "不下单", "trade_confidence": 0}}), encoding="utf-8")
    monkeypatch.setattr(cycle, "run", _forbidden("run"))          # 不应再单独跑 PA
    monkeypatch.setattr(cycle, "load_latest_record", lambda sym: ({}, {}))
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: None)
    btc = cycle.POOL_BY_SYMBOL["BTC"]
    cycle.trade_one(btc, "15m", pa=SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert "PA 决策：outcome=wait" in _log(sandbox)
    cycle.trade_one(btc, "15m", pa=SimpleNamespace(returncode=1, stdout="x", stderr="boom"))
    assert "PA 分析失败 rc=1" in _log(sandbox)
