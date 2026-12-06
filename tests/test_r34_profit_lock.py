"""2026-11-30 r3.4：手动仓浮盈保护；手动仓检查频率按状态变；股票开盘头 15 分钟不开新仓。
用户原话：“批准 r3.3，同时保护浮盈”“监控时间要动态调整，不同状态下的监控时间不一样，周末单、隔夜单、币单、股票单”
“还要考虑竞价和开盘那一瞬间的波动”。所有 OKX 调用都打桩。"""
from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import auto_trade_cycle as cycle
from test_r32_staged_exits import FakeEx, _wire, tg  # noqa: F401  （tg 是 fixture）

ROOT = Path(__file__).resolve().parents[1]
INST = "SOXL-USDT-SWAP"
MANUAL_FILL = {"posSide": "long", "side": "buy", "tag": "", "ts": "1000", "fillPx": "100"}
POS = {"posSide": "long", "pos": "3", "avgPx": "100", "margin": "10", "cTime": "1000", "liqPx": "90", "mgnMode": "isolated"}


def test_lock_levels(tg):  # noqa: F811
    assert tg._manual_lock_px("long", 100.0, 100.5, 0.01) is None                    # 浮盈不到 1%：只有防爆仓兜底
    assert tg._manual_lock_px("long", 100.0, 101.2, 0.01) == 100.1                   # 1%：保本（+0.1%）
    assert tg._manual_lock_px("long", 100.0, 103.0, 0.01) == 101.5                   # 2% 以上：锁一半
    assert tg._manual_lock_px("short", 100.0, 97.0, 0.01) == 98.5
    assert tg._manual_lock_px("short", 100.0, 98.8, 0.01) == 99.9


def test_backstop_turns_into_a_trailing_profit_lock(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[MANUAL_FILL], price=100.5)
    _wire(monkeypatch, tg, ex)
    run = lambda: tg.protect_manual_positions(INST, lambda m: None, 0.01)  # noqa: E731
    run()
    assert ex.sls() == [(92.5, 3.0)]                                                  # 先是只防爆仓
    ex.price = 101.2
    run()
    assert ex.sls() == [(100.1, 3.0)]                                                 # 浮盈 1.2%：挪到保本
    ex.price = 103.0
    run()
    assert ex.sls() == [(101.5, 3.0)]                                                 # 浮盈 3%：锁一半
    ex.price = 102.0
    run()
    assert ex.sls() == [(101.5, 3.0)]                                                 # 回落：只上不下
    ex.price = 104.0
    run()
    assert ex.sls() == [(102.0, 3.0)]                                                 # 新高：跟着挪


def test_user_stop_tighter_wins_looser_keeps_the_lock(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[MANUAL_FILL], price=103.0)
    _wire(monkeypatch, tg, ex)
    run = lambda: tg.protect_manual_positions(INST, lambda m: None, 0.01)  # noqa: E731
    ex.algos.append({"instId": INST, "side":"sell", "ordType":"conditional", "slOrdPx":"-1", "slTriggerPxType":"last", "tdMode":"isolated", "algoId": "u", "posSide": "long", "slTriggerPx": "95", "sz": "3", "state": "live", "tag": ""})
    run()
    assert sorted(ex.sls()) == [(95.0, 3.0), (101.5, 3.0)]                           # 用户的止损松：系统再加一张锁利
    ex.algos = [a for a in ex.algos if a["algoId"] != "u"] + [
        {"instId": INST, "side":"sell", "ordType":"conditional", "slOrdPx":"-1", "slTriggerPxType":"last", "tdMode":"isolated", "algoId": "u2", "posSide": "long", "slTriggerPx": "102", "sz": "3", "state": "live", "tag": ""}]
    run()
    assert ex.sls() == [(102.0, 3.0)] and ex.algos[0]["algoId"] == "u2"              # 用户的更紧：系统撤掉自己的
    assert not [c for c in ex.calls if "u2" in c or "u" in c]                         # 用户的单从来不碰


def test_monitoring_frequency_depends_on_state():
    spec = importlib.util.spec_from_file_location("manual_guard_r34", ROOT / "ops" / "manual_guard.py")
    mg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mg)
    sunday = datetime(2026, 11, 29, 17, 1, tzinfo=timezone.utc)                        # 周日 12:01 美东
    session = datetime(2026, 12, 1, 16, 1, tzinfo=timezone.utc)                        # 周二 11:01 美东（常规时段）
    opening = datetime(2026, 12, 1, 14, 36, tzinfo=timezone.utc)                       # 周二 09:36 美东（开盘后）
    assert mg.due(INST, sunday, cycle) and mg.due(INST, opening, cycle)               # 周末、开盘前后：每分钟
    assert mg.due(INST, session, cycle)
    assert not mg.due("NVDA-USDT-SWAP", session, cycle)
    assert mg.due("BTC-USDT-SWAP", datetime(2026, 12, 1, 16, 2, tzinfo=timezone.utc), cycle)
    assert not mg.due("BTC-USDT-SWAP", session, cycle)                                # 币：每 2 分钟


def test_no_new_stock_entries_in_the_first_15_minutes():
    assert cycle.stock_entries_closed(datetime(2026, 12, 1, 14, 40, tzinfo=timezone.utc))       # 09:40 美东
    assert not cycle.stock_entries_closed(datetime(2026, 12, 1, 14, 50, tzinfo=timezone.utc))   # 09:50 美东
    assert cycle.STOCK_OPEN_BUFFER_MIN == 15


# ── r3.4.1：最有利价格加上 1 分钟 K 线收盘价 ──────────────────────────────────────────────

def test_peak_uses_one_minute_closes_between_checks(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[MANUAL_FILL], price=102.5)
    _wire(monkeypatch, tg, ex)
    base = ex.okx_json

    def okx_json(*args, timeout=60):
        if args[:2] == ("market", "candles"):   # 两次检查之间冲到过 104（收盘价），现在回到 102.5；开仓前的不算
            return [["70000", "103", "104.8", "102.9", "104", "1", "1", "1", "1"],
                    ["0", "99", "110", "98", "109", "1", "1", "1", "1"]]
        return base(*args, timeout=timeout)
    monkeypatch.setattr(tg, "_okx_json", okx_json)
    p = dict(POS, cTime="61000")
    ex.positions = [p]
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    assert ex.sls() == [(102.0, 3.0)]            # 按 104 锁一半（不是按现价 102.5 的 101.25；也不按最高价 104.8）
    assert tg._recent_1m_closes(INST, 61000) == [104.0]


def test_peak_falls_back_to_live_price_when_candles_fail(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[MANUAL_FILL], price=102.5)
    _wire(monkeypatch, tg, ex)
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    assert ex.sls() == [(101.25, 3.0)]
