"""2026-11-30 r3.2：三年日线 / 周线（market_history）、周线参考调仓位、股票两种运行状态（交易时段 / 休市时段）。
用户原话：“历史数据也要考虑的”“以日线为主要，周线来参考”“k线都可以包含历史数据，所以都去拉到三年前”
“股票合约在休市和交易日应该是不同的运行状态”“周末是否也可以考虑票做趋势”。所有网络和 OKX 调用都打桩。"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

import auto_trade_cycle as cycle
import market_history as mh
import pa_rules_run


def _ts(s):   # "2026-11-27 14:30" UTC → 秒
    return datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp()


def _yahoo(rows):
    return {"chart": {"result": [{"timestamp": [int(_ts(t)) for t, *_ in rows],
                                  "indicators": {"quote": [{"open": [r[1] for r in rows], "high": [r[2] for r in rows],
                                                            "low": [r[3] for r in rows], "close": [r[4] for r in rows]}]}}]}}


# ── 解析 ──────────────────────────────────────────────────────────────────────────────

def test_yahoo_daily_merges_the_extra_quote_row_and_skips_today_until_close():
    rows = [("2026-11-25 14:30", 10, 11, 9, 10.5), ("2026-11-26 14:30", 10.5, 12, 10, 11.0),
            ("2026-11-27 14:30", 11, 11.5, 10.8, 11.2), ("2026-11-27 18:00", 11.2, 11.9, 10.7, 11.6)]
    during = mh.parse_yahoo(_yahoo(rows), "1d", now=_ts("2026-11-27 19:00"))       # 美东 14:00：当天还没收
    assert [r[4] for r in during] == [10.5, 11.0]
    after = mh.parse_yahoo(_yahoo(rows), "1d", now=_ts("2026-11-28 02:00"))
    assert [r[4] for r in after] == [10.5, 11.0, 11.6] and after[-1][2:4] == (11.9, 10.7)   # 重复那行合进当天


def test_yahoo_weekly_groups_by_monday_and_waits_for_friday_close():
    rows = [("2026-11-16 05:00", 10, 12, 9, 11), ("2026-11-23 05:00", 11, 13, 10, 12),
            ("2026-11-27 18:00", 12, 13.5, 11.5, 13)]
    mid = mh.parse_yahoo(_yahoo(rows), "1w", now=_ts("2026-11-26 18:00"))
    assert [r[4] for r in mid] == [11]                                               # 这周还没收完
    done = mh.parse_yahoo(_yahoo(rows), "1w", now=_ts("2026-11-29 19:00"))
    assert [r[4] for r in done] == [11, 13] and done[-1][2] == 13.5


def test_okx_rows_closed_only_and_paging_stops_at_three_years():
    assert mh.parse_okx([["3000", "1", "2", "0.5", "1.5", "0", "0", "0", "0"],
                         ["2000", "1", "2", "0.5", "1.4", "0", "0", "0", "1"],
                         ["2000", "1", "2", "0.5", "1.4", "0", "0", "0", "1"],
                         ["1000", "1", "2", "0.5", "1.3", "0", "0", "0", "1"]]) == \
        [(1.0, 1.0, 2.0, 0.5, 1.3), (2.0, 1.0, 2.0, 0.5, 1.4)]
    now = _ts("2026-11-30 00:00")
    day = 86400 * 1000
    pages = []

    def get(url):
        pages.append(url)
        start = int(now * 1000) - (len(pages) - 1) * 100 * day
        return {"data": [[str(start - i * day), "1", "2", "0.5", "1", "0", "0", "0", "1"] for i in range(100)]}
    rows = mh.fetch_okx("BTC-USDT-SWAP", "1d", get=get, now=now, sleep=lambda s: None)
    assert 11 <= len(pages) <= 12 and "bar=1Dutc" in pages[0] and "after=" in pages[1]
    assert rows[0][0] >= now - 3 * 365.25 * 86400 - 1 and len(rows) == pytest.approx(1096, abs=2)


def test_series_uses_underlying_history_then_cache_then_perp(monkeypatch, tmp_path):
    calls = []
    good = _yahoo([("2026-11-2%d 14:30" % d, 1, 2, 0.5, 1 + d / 10) for d in range(3, 8)])

    def get(url):
        calls.append(url)
        if "yahoo" in url:
            return good
        raise RuntimeError("offline")
    now = _ts("2026-11-29 12:00")
    s1 = mh.series("SOXL", "SOXL-USDT-SWAP", "1d", now=now, get=get)
    assert s1["source"] == "yahoo" and len(s1["rows"]) == 5 and (mh.HISTORY_DIR / "SOXL_1d.json").exists()
    assert mh.series("SOXL", "SOXL-USDT-SWAP", "1d", now=now + 60, get=get) is s1   # 12 小时内不重拉
    monkeypatch.setattr(mh, "_MEM", {})
    s2 = mh.series("SOXL", "SOXL-USDT-SWAP", "1d", now=now + 20 * 3600, get=lambda u: (_ for _ in ()).throw(OSError()))
    assert s2["source"] == "cache" and len(s2["rows"]) == 5                           # 拉不到：用 7 天内的缓存
    monkeypatch.setattr(mh, "_MEM", {})
    (mh.HISTORY_DIR / "SOXL_1d.json").unlink()
    perp = {"data": [[str(int(now * 1000) - i * 86400000), "1", "2", "0.5", "1.2", "0", "0", "0", "1"] for i in range(30)]}
    s3 = mh.series("SOXL", "SOXL-USDT-SWAP", "1d", now=now, get=lambda u: perp if "okx" in u else (_ for _ in ()).throw(OSError()))
    assert s3["source"] == "okx-perp" and len(s3["rows"]) == 30                      # 再退回合约自己的日线


def test_htf_factor_only_reduces():
    bear_week = {"above": False, "below": True}
    assert mh.htf_factor({"weekly": bear_week, "pos52": 0.5}, True) == (0.5, "周线 520 偏空，和这单方向相反")
    assert mh.htf_factor({"weekly": bear_week, "pos52": 0.5}, False)[0] == 1.0
    f, why = mh.htf_factor({"weekly": bear_week, "pos52": 0.04}, False)              # 贴着一年低点做空
    assert f == 0.5 and "52 周区间的 4%" in why
    assert mh.htf_factor({"weekly": bear_week, "pos52": 0.95}, True)[0] == 0.25       # 两条都中：四分之一
    assert mh.htf_factor({"weekly": None, "pos52": None}, True) == (1.0, "")
    assert mh.STOCK_SYMBOLS == {x["symbol"] for x in cycle._CORE_STOCKS} | set(cycle.EXTRA_STOCKS)   # r3.8 含候选


def test_stock_daily_trend_uses_underlying_history(monkeypatch):
    rows = [(i, 1, 2, 0.5, 100.0 - i) for i in range(30)]                             # 旧到新：一路下跌
    monkeypatch.setattr(mh, "series", lambda sym, inst, iv, now=None, get=None: {"rows": rows, "source": "yahoo"})
    c = pa_rules_run.fetch_closes("SOXL", "1d", 40)
    assert c[0] == 71.0 and len(c) == 30 and pa_rules_run.CLOSES_SRC["SOXL"] == "yahoo"


# ── 股票两种运行状态 ─────────────────────────────────────────────────────────────────

SUNDAY = datetime(2026, 11, 29, 17, 0, tzinfo=timezone.utc)      # 美东周日 12:00（正股休市）
TUE_0330 = datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)     # 美东周二 03:30（离正股盘前开始 30 分钟）
TUE_1100 = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)     # 美东周二 11:00（交易时段）


def test_entry_gates_differ_between_session_and_closed_systems():
    assert not cycle._stock_entries_stopped("stocks1h", SUNDAY) and not cycle._stock_entries_stopped("stocks15", SUNDAY)
    assert cycle._stock_entries_stopped("stocks", SUNDAY)                             # 交易时段的系统周末不开
    assert cycle._stock_entries_stopped("stocks1h", TUE_0330)                         # 离正股开始交易不到 1 小时
    assert cycle._stock_entries_stopped("stocks1h", TUE_1100) and not cycle._stock_entries_stopped("stocks", TUE_1100)
    assert cycle.MARKET_RULES["stocks1h"]["closed"] and cycle.MARKET_RULES["stocks1h"]["trend_timeframe"] is None
    assert cycle.MARKET_RULES["stocks"]["trend_timeframe"] == "1d" and not cycle.MARKET_RULES["stocks"].get("closed")
    assert cycle._closed_flatten_window(TUE_0330 + (TUE_0330 - TUE_0330).__class__(minutes=20))   # 03:50：收尾
    assert not cycle._closed_flatten_window(SUNDAY) and not cycle._closed_flatten_window(TUE_1100)


@pytest.fixture
def rsb(monkeypatch, tmp_path):
    for name, val in (("BASE", tmp_path), ("LOG", tmp_path / "auto_trade.log"),
                      ("TRADE_JOURNAL", tmp_path / "trade_journal.jsonl"),
                      ("RULES_PENDING_FILE", tmp_path / "rules_pending.json"),
                      ("RANGE_STATE_FILE", tmp_path / "range_state.json"),
                      ("RULES_SHADOW_LOG", tmp_path / "rules_shadow.jsonl")):
        monkeypatch.setattr(cycle, name, val)
    monkeypatch.setattr(cycle, "MANUAL_BUSY", set())
    monkeypatch.setattr(cycle, "SYSTEM_POS_INSTS", set())
    return tmp_path


def _trade(system, symbol="SOXL", tier="确认"):
    return {"symbol": symbol, "outcome": "trade", "setup": "H2", "system": system,
            "plan": {"order_direction": "做多", "entry_price": 38.8, "stop_loss_price": 38.2,
                     "take_profit_price": 39.4, "take_profit_price_2": 40.0, "take_profit_price_3": 40.6,
                     "stop_stages": [38.5, 38.35], "tier": tier}}


def test_closed_hours_stock_setups_register_with_their_own_gate(monkeypatch, rsb):
    placed = []
    monkeypatch.setattr(cycle, "place_rule_trigger",
                        lambda sym, st, reserved=0.0: placed.append((sym["symbol"], st["system"])) or ("A1", 12.5))
    now = SUNDAY.timestamp()
    pend = cycle.register_rule_setups([_trade("stocks1h")], now=now)
    st = pend["SOXL-USDT-SWAP"]
    assert placed == [("SOXL", "stocks1h")] and st["system"] == "stocks1h" and st["expires"] - st["created"] == 7200
    assert st["tp3"] == 40.6 and st["stages"] == [38.5, 38.35]
    # 同一标的已有 1H 的单：15m 的不登记
    cycle.register_rule_setups([_trade("stocks15", tier="15m")], now=now + 60)
    assert placed == [("SOXL", "stocks1h")]
    # 交易时段的股票系统周末不登记
    assert "TSLA-USDT-SWAP" not in cycle.register_rule_setups([_trade("stocks", symbol="TSLA")], now=now + 120)


def test_closed_margin_and_weekly_reference_in_order_context(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "trend_allows", lambda t, d, l: (True, ""))
    monkeypatch.setattr(mh, "htf_context", lambda s, i, price=None, now=None, get=None: {
        "weekly": {"above": False, "below": True}, "pos52": 0.5, "src_weekly": "yahoo"})
    sym = cycle.POOL_BY_SYMBOL["SOXL"]
    st = {"side": "long", "entry": 38.8, "stop": 38.2, "tp1": 39.4, "tp2": 40.0, "tp3": 40.6, "stages": [38.5],
          "market": "stocks", "system": "stocks1h", "tier": "确认"}
    dec, _, label, factor = cycle._rule_order_context(sym, st, "突破单")
    assert label == "股休-确认" and factor == pytest.approx(0.125)                   # 四分之一仓 × 周线反向减半
    assert dec["take_profit_price_3"] == 40.6 and dec["stop_stages"] == [38.5]
    assert st["htf"]["factor"] == 0.5 and "周线 520 偏空" in st["htf"]["why"]
    st2 = dict(st, system="stocks", side="short")                                    # 周线偏空、做空：不减
    _, _, label2, factor2 = cycle._rule_order_context(sym, st2, "突破单")
    assert label2 == "股-确认" and factor2 == cycle.RULES_MARGIN_FACTOR


def test_closed_hours_positions_are_flattened_before_the_open(monkeypatch, rsb):
    t_closed = datetime(2026, 11, 29, 20, 0, tzinfo=timezone.utc).timestamp() * 1000     # 周日 15:00 美东开的
    t_session = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc).timestamp() * 1000    # 周五交易时段开的
    pos = {"SOXL-USDT-SWAP": [{"posSide": "long", "pos": 3.0, "cTime": t_closed}],
           "TSLA-USDT-SWAP": [{"posSide": "short", "pos": 1.0, "cTime": t_session}],
           "NVDA-USDT-SWAP": [{"posSide": "long", "pos": 2.0, "cTime": t_closed}]}
    monkeypatch.setattr(cycle, "positions", lambda inst: pos.get(inst, []))
    monkeypatch.setattr(cycle, "_owner", lambda inst, q: "manual" if inst == "NVDA-USDT-SWAP" else "system")
    closed = []
    monkeypatch.setattr(cycle.trade_guard, "close_position_market", lambda inst, side, log: closed.append(inst) or True)
    cycle.flatten_closed_stock_trend(SUNDAY)                                           # 周日中午：不收尾
    assert closed == []
    cycle.flatten_closed_stock_trend(datetime(2026, 11, 30, 8, 50, tzinfo=timezone.utc))   # 周一 03:50 美东
    assert closed == ["SOXL-USDT-SWAP"]                                               # 交易时段开的、手动的都不平
    assert "手动单" in (rsb / "auto_trade.log").read_text(encoding="utf-8")


# ── r3.5：试仓单的仓位 ─────────────────────────────────────────────────────────────

def test_trial_tier_gets_an_eighth(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "trend_allows", lambda t, d, l: (True, ""))
    monkeypatch.setattr(mh, "htf_context", lambda s, i, price=None, now=None, get=None: {"weekly": None, "pos52": None})
    base = {"side": "long", "entry": 38.8, "stop": 38.2, "tp1": 39.4, "tp2": 40.0, "tier": "试仓"}
    _, _, label, f = cycle._rule_order_context(cycle.POOL_BY_SYMBOL["SOL"], dict(base, market="crypto", system="crypto"), "突破单")
    assert label == "币-试仓" and f == pytest.approx(0.125)
    _, _, label, f = cycle._rule_order_context(cycle.POOL_BY_SYMBOL["SOXL"], dict(base, market="stocks", system="stocks1h"), "突破单")
    assert label == "股休-试仓" and f == pytest.approx(0.125)                          # 休市时段：试仓照样八分之一
    _, _, _, f = cycle._rule_order_context(cycle.POOL_BY_SYMBOL["SOXL"], dict(base, market="stocks", system="stocks1h", tier="确认"), "突破单")
    assert f == pytest.approx(0.25)
