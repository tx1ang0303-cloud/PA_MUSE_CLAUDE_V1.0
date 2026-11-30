"""2026-11-29 r2.3：美股休市日/提前收盘、选标按美东交易日缓存、进入 PA 的标的记录波动。"""
from __future__ import annotations

import importlib.util
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import auto_trade_cycle as cycle

_spec = importlib.util.spec_from_file_location(
    "analyze_data", Path(__file__).resolve().parents[1] / "ops" / "analyze_data.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)


def U(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


def _forbidden(name):
    def _fail(*args, **kwargs):
        raise AssertionError(f"测试里意外调用了 {name}")
    return _fail


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "SELECTION_FILE", tmp_path / "selection.json")
    monkeypatch.setattr(cycle, "okx_json", _forbidden("okx_json"))
    return tmp_path


def test_holidays_and_early_close():
    assert not cycle.in_us_session(U(2026, 11, 26, 15, 0))     # 感恩节 10:00 美东：休市
    assert cycle.in_us_session(U(2026, 11, 27, 17, 0))         # 感恩节次日 12:00 美东：开
    assert not cycle.in_us_session(U(2026, 11, 27, 18, 30))    # 13:30 美东：已提前收盘
    assert not cycle.in_us_session(U(2026, 12, 25, 15, 0))     # 圣诞
    assert not cycle.in_us_session(U(2026, 12, 24, 18, 30))    # 平安夜 13:30 美东：已收盘
    assert cycle.in_us_session(U(2026, 11, 30, 15, 0))         # 普通周一盘中
    assert cycle.active_modes(U(2026, 11, 26, 15, 0)) == ["crypto"]


def test_calendar_sanity():
    for d in cycle.US_MARKET_HOLIDAYS | cycle.US_EARLY_CLOSES:
        assert date.fromisoformat(d).weekday() < 5, d        # 都是工作日
    assert not cycle.US_MARKET_HOLIDAYS & cycle.US_EARLY_CLOSES
    assert max(cycle.US_MARKET_HOLIDAYS | cycle.US_EARLY_CLOSES) <= cycle.US_CALENDAR_LAST_DATE


def test_us_session_date_spans_beijing_midnight():
    # 美东 11-30 的时段：北京 11-30 22:30 开盘，跨过北京 0 点到 12-01 05:00 收盘，美东日期不变
    assert cycle.us_session_date(U(2026, 11, 30, 14, 35)) == "2026-11-30"
    assert cycle.us_session_date(U(2026, 11, 30, 20, 55)) == "2026-11-30"


def test_selection_cached_per_us_session(monkeypatch, sandbox):
    monkeypatch.setattr(cycle, "MAX_SLOTS", 3)   # r3.8 起 5 个；这里验证按交易时段缓存（按原来 3 个的数据）
    amps = {"SOXL": 0.09, "NVDA": 0.08, "TQQQ": 0.07, "MSTR": 0.06,
            "COIN": 0.05, "TSLA": 0.04, "PLTR": 0.03, "QQQ": 0.02}
    monkeypatch.setattr(cycle, "in_us_session", lambda now_utc=None: True)
    monkeypatch.setattr(cycle, "us_session_date", lambda now_utc=None: "2026-11-30")
    monkeypatch.setattr(cycle, "fetch_amplitude", lambda inst: amps[inst.split("-")[0]])
    first = [s["symbol"] for s in cycle.get_selection("stocks")]
    assert first == ["SOXL", "MSTR", "TSLA"]
    saved = json.loads((sandbox / "selection.json").read_text(encoding="utf-8"))
    assert saved["session"] == "2026-11-30"
    # 同一个交易时段（哪怕北京日期已经变了）：沿用，不再查振幅
    monkeypatch.setattr(cycle, "fetch_amplitude", _forbidden("fetch_amplitude"))
    monkeypatch.setattr(cycle, "beijing_today", lambda: ("2026-12-01", 1))
    assert [s["symbol"] for s in cycle.get_selection("stocks")] == first
    # 下一个交易时段：重排
    amps2 = dict(amps, PLTR=0.2)
    monkeypatch.setattr(cycle, "us_session_date", lambda now_utc=None: "2026-12-01")
    monkeypatch.setattr(cycle, "fetch_amplitude", lambda inst: amps2[inst.split("-")[0]])
    assert [s["symbol"] for s in cycle.get_selection("stocks")] == ["PLTR", "SOXL", "MSTR"]


def test_atr_logged_for_analyzed_symbols_and_parsed_by_analysis(monkeypatch, sandbox):
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst: 0)
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: {"SOL-USDT-SWAP": 0.0021}.get(inst, 0.0012))
    todo = cycle.symbols_for_pa([cycle.POOL_BY_SYMBOL["SOL"], cycle.POOL_BY_SYMBOL["BTC"]])
    assert [s["symbol"] for s in todo] == ["SOL"]
    lines = (sandbox / "auto_trade.log").read_text(encoding="utf-8").splitlines()
    assert any("15m 波动 0.210%，进入本轮 PA" in line for line in lines)
    # 分析脚本能解析这两种日志
    lines.append("2026-11-30 22:00:40 [SOL-USDT-SWAP] PA 决策：outcome=wait 方向=None 类型=不下单 信心=30 入场=None")
    atr = an.atr_outcomes(lines)
    assert atr["0.20%–0.25%"] == {"PA": 1, "wait": 1}
    assert atr["0.00%–0.15%"] == {"预筛跳过": 1}


def test_journal_and_shadow_rows_have_epoch():
    src = (Path(__file__).resolve().parents[1] / "auto_trade_cycle.py").read_text(encoding="utf-8")
    assert src.count('"epoch": round(time.time(), 1)') == 4   # 执行记录、Tier 2b 影子单、规则影子记录（r2.6）、区间记录（r3.0）
