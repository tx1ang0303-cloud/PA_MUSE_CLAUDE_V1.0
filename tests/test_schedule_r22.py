"""市场时段、标的预筛与规则周期配置。"""
from __future__ import annotations

from datetime import datetime, timezone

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
    monkeypatch.setattr(cycle, "okx_json", _forbidden("okx_json"))
    return tmp_path


def _log(tmp_path):
    p = tmp_path / "auto_trade.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def U(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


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


def test_rule_timeframes():
    assert cycle.MARKET_RULES["stocks"]["timeframe"] == "15m"
    assert cycle.MARKET_RULES["crypto"]["timeframe"] == "1h"
    assert cycle.MARKET_RULES["crypto4h"]["timeframe"] == "4h"
