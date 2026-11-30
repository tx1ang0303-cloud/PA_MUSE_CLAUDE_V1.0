"""2026-11-30 r3.8：币和股票同时做的标的各 5 个；候选池加大（核心池之外按交易所的合约信息和 24 小时成交额挑，
每个市场最多 16 个能开新仓）。用户原话：“现在不再消耗token的情况下，币和票都可以放到5个吧，加大资金利用率”
“标的的候选池也应该大一些”“你自行审查优化，按最优版本调整”“调整完之后直接上线”。所有交易所调用都打桩。"""
from __future__ import annotations

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge
import universe
from test_r37_risk_sizing import DEC, _wire_guards

NOW = 1_800_000_000_000.0   # 毫秒
DAY = 86_400_000


def _inst(sym, cat, ct=1.0, lot=0.01, tick=0.01, mn=None, lever="50", state="live", days=400):
    return {"instId": f"{sym}-USDT-SWAP", "settleCcy": "USDT", "ctType": "linear", "ctVal": str(ct), "lotSz": str(lot),
            "tickSz": str(tick), "minSz": str(mn if mn is not None else lot), "lever": lever, "state": state,
            "instCategory": cat, "listTime": str(int(NOW - days * DAY))}


def _tick(sym, last, turnover):
    return {"instId": f"{sym}-USDT-SWAP", "last": str(last), "volCcy24h": str(turnover / last)}


CORE = {"stocks": ["SOXL", "TSLA"], "crypto": ["BTC", "ETH"]}
EXTRAS = {"stocks": ["AAPL", "MSFT", "AMZN", "NEWCO", "THIN", "CRYPTOX"],
          "crypto": ["ADA", "SUI", "PEPE", "LOWLEV", "BABY", "GONE", "BIGMIN"]}
PARAMS = {"stocks": {"max_pool": 4, "min_turnover": 1e6, "min_days": 7, "min_price": 1.0, "min_lever": 10},
          "crypto": {"max_pool": 4, "min_turnover": 2e7, "min_days": 30, "min_price": 0.01, "min_lever": 10}}


def _rows():
    inst = [_inst("SOXL", "3"), _inst("TSLA", "3"), _inst("BTC", "1", ct=0.01, tick=0.1), _inst("ETH", "1", ct=0.1),
            _inst("AAPL", "3"), _inst("MSFT", "3"), _inst("AMZN", "3"), _inst("NEWCO", "3", days=2),
            _inst("THIN", "3"), _inst("CRYPTOX", "1"),
            _inst("ADA", "1", ct=100, lot=0.1, tick=0.0001), _inst("SUI", "1"), _inst("PEPE", "1", ct=1e7, tick=1e-9),
            _inst("LOWLEV", "1", lever="5"), _inst("BABY", "1", days=10), _inst("BIGMIN", "1", lot=0.01, mn=1)]
    inst += [_inst(f"FILL{i}", "1") for i in range(20)]   # 交易所合约很多（太少会当成数据不对）
    ticks = [_tick("SOXL", 40, 5e7), _tick("TSLA", 400, 9e7), _tick("BTC", 95000, 5e9), _tick("ETH", 3500, 3e9),
             _tick("AAPL", 230, 3e6), _tick("MSFT", 500, 8e6), _tick("AMZN", 220, 5e6), _tick("NEWCO", 50, 9e6),
             _tick("THIN", 20, 2e5), _tick("CRYPTOX", 5, 9e7),
             _tick("ADA", 0.7, 3e8), _tick("SUI", 3.5, 4e8), _tick("PEPE", 0.00001, 5e8), _tick("LOWLEV", 2, 9e7),
             _tick("BABY", 1, 9e7), _tick("BIGMIN", 3, 9e7)]
    ticks += [_tick(f"FILL{i}", 1, 1e6) for i in range(20)]
    return inst, ticks


def _core(symbols, wrong_ct=None):
    return [{"symbol": s, "inst": f"{s}-USDT-SWAP", "long_margin": 100.0, "short_margin": 50.0,
             "ct_val": (wrong_ct or {}).get(s, 1.0), "lot_sz": 0.1, "tick_sz": 0.01} for s in symbols]


def test_build_picks_liquid_extras_with_exchange_specs():
    inst, ticks = _rows()
    cache, _ = universe.build(inst, ticks, CORE, EXTRAS, PARAMS, NOW)
    assert cache["active"]["stocks"] == ["SOXL", "TSLA", "MSFT", "AMZN"]     # 核心 + 成交额前 2（每个市场最多 4）
    assert cache["active"]["crypto"] == ["BTC", "ETH", "SUI", "ADA"]
    w = cache["why"]
    assert "以外" in w["AAPL"]                                               # 够格但排在名额以外
    assert "上线不到" in w["NEWCO"] and "成交额" in w["THIN"] and "品类" in w["CRYPTOX"]
    assert "价格" in w["PEPE"] and "杠杆" in w["LOWLEV"] and "上线不到" in w["BABY"] and "没有" in w["GONE"]
    assert "最小下单量" in w["BIGMIN"]
    assert cache["meta"]["ADA-USDT-SWAP"]["ct_val"] == 100.0                  # 面值用交易所的
    assert "AAPL-USDT-SWAP" not in cache["meta"]                              # 没挑上过的不进池子
    assert universe.build([], [], CORE, EXTRAS, PARAMS, NOW)[0] is None       # 交易所数据不对：沿用上次的


def test_build_is_sticky_and_pools_mark_inactive():
    inst, ticks = _rows()
    first, _ = universe.build(inst, ticks, CORE, EXTRAS, PARAMS, NOW)
    ticks2 = [t for t in ticks if t["instId"] != "SUI-USDT-SWAP"]             # SUI 这次取不到行情：挑不上
    second, _ = universe.build(inst, ticks2, CORE, EXTRAS, PARAMS, NOW + DAY, old=first)
    assert "SUI" not in second["active"]["crypto"] and "SUI-USDT-SWAP" in second["meta"]   # 合约信息留着
    st, cr = universe.pools(second, _core(["SOXL", "TSLA"]), _core(["BTC", "ETH"], {"BTC": 0.02}), EXTRAS)
    by = {s["symbol"]: s for s in st + cr}
    assert by["SUI"]["active"] is False and by["SUI"]["extra"]                # 只防护、不开新仓
    assert by["ADA"]["active"] is True and by["ADA"]["ct_val"] == 100.0 and by["ADA"]["max_lever"] == 50
    assert by["BTC"]["ct_val"] == 0.01 and by["SOXL"]["lot_sz"] == 0.01       # 写死的和交易所不一样：以交易所为准
    assert [s["symbol"] for s in universe.pools({}, _core(["SOXL"]), _core(["BTC"]), EXTRAS)[0]] == ["SOXL"]


def test_refresh_applies_once_per_window_and_keeps_old_on_failure(monkeypatch, tmp_path):
    inst, ticks = _rows()
    for name in ("POOL_STOCKS", "POOL_CRYPTO", "POOL"):
        monkeypatch.setattr(cycle, name, list(getattr(cycle, name)))
    monkeypatch.setattr(cycle, "POOL_BY_SYMBOL", dict(cycle.POOL_BY_SYMBOL))
    monkeypatch.setattr(cycle, "INSTRUMENTS_FILE", tmp_path / "instruments_meta.json")
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    calls = []
    monkeypatch.setattr(cycle, "okx_json", lambda *a: calls.append(a) or (inst if a[1] == "instruments" else ticks))
    assert cycle.refresh_universe(now=NOW / 1000)
    assert {"AAPL", "MSFT", "AMZN"} <= {s["symbol"] for s in cycle._active(cycle.POOL_STOCKS)}
    assert {"ADA", "SUI"} <= {s["symbol"] for s in cycle._active(cycle.POOL_CRYPTO)}
    assert cycle.POOL_BY_SYMBOL["ADA"]["ct_val"] == 100.0 and cycle.POOL_BY_SYMBOL["BTC"]["ct_val"] == 0.01
    assert len(cycle.POOL) == len(cycle.POOL_STOCKS) + len(cycle.POOL_CRYPTO)
    assert not cycle.refresh_universe(now=NOW / 1000 + 3600) and len(calls) == 2   # 6 小时内不重拉
    monkeypatch.setattr(cycle, "okx_json", lambda *a: {})                     # 拉不到：沿用上次的
    assert not cycle.refresh_universe(now=NOW / 1000 + 7 * 3600)
    assert "ADA" in cycle.POOL_BY_SYMBOL
    assert "候选池" in (tmp_path / "auto_trade.log").read_text(encoding="utf-8")


def test_inactive_symbols_are_not_analysed(monkeypatch):
    pool = [dict(s) for s in cycle.POOL_CRYPTO]
    pool[0]["active"] = False
    monkeypatch.setattr(cycle, "POOL_CRYPTO", pool)
    seen = []
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: seen.append(inst) or 0.01)
    monkeypatch.setattr(cycle, "symbols_for_pa", lambda lst, limit=None: lst[:limit])
    monkeypatch.setattr(cycle, "log", lambda m: None)
    todo = cycle.rotate_crypto()
    assert pool[0]["inst"] not in seen and len(todo) == cycle.CRYPTO_SLOTS == 5


def test_pick_fills_five_slots():
    ranked = [("SOXL", 0.09), ("NVDA", 0.08), ("TQQQ", 0.07), ("MSTR", 0.06), ("COIN", 0.05), ("TSLA", 0.04),
              ("PLTR", 0.03), ("QQQ", 0.02)]
    assert cycle.pick_uncorrelated(ranked, 5) == ["SOXL", "MSTR", "TSLA", "PLTR", "NVDA"]   # 4 组不够 5 个：补同组的
    assert cycle.pick_uncorrelated(ranked, 3) == ["SOXL", "MSTR", "TSLA"]
    assert cycle.MAX_SLOTS == cycle.MAX_SYMBOLS_PER_MARKET == 5


def test_exchange_max_leverage_caps_the_bridge(monkeypatch, tmp_path):
    assert bridge.dynamic_leverage(True, 100.0, 99.8, 60, max_lever=10) == "10"
    assert int(bridge.dynamic_leverage(True, 100.0, 99.8, 60)) > 10
    _c, d = bridge.build_commands(DEC, "X-USDT-SWAP", 1.0, 1.0, 1.0, 0.01, 0.01, risk_usdt=5.0, max_margin=200.0,
                                  max_lever=10)
    assert d["lever"] == "10" and d["risk_usdt"] <= 5.0 + 1e-9                 # 杠杆低了占的保证金多，亏的钱不变
    calls = _wire_guards(monkeypatch, tmp_path, "TRIGGER_ALGO_ID=A1\n")
    sym = dict(cycle.POOL_BY_SYMBOL["SOL"], max_lever=20)
    cycle.guards_and_execute(sym, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True, risk_factor=0.5)
    assert calls[0][calls[0].index("--max-lever") + 1] == "20"


def test_candidate_lists_are_clean():
    assert not set(cycle.EXTRA_STOCKS) & set(cycle.EXTRA_CRYPTO)
    assert not set(cycle.EXTRA_STOCKS) & {s["symbol"] for s in cycle._CORE_CRYPTO}
    assert not set(cycle.EXTRA_CRYPTO) & {s["symbol"] for s in cycle._CORE_STOCKS}
    assert len(set(cycle.EXTRA_STOCKS)) == len(cycle.EXTRA_STOCKS) and len(set(cycle.EXTRA_CRYPTO)) == len(cycle.EXTRA_CRYPTO)
    assert cycle.POOL_MAX_PER_MARKET == 16
