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


def test_refresh_is_disabled_in_r40(monkeypatch, tmp_path):
    # r4.0（用户 2026-12-02“改为核心池”）：动态筛选关闭——refresh_universe 不再拉取、不再重挑，直接返回 False
    for name in ("POOL_STOCKS", "POOL_CRYPTO", "POOL"):
        monkeypatch.setattr(cycle, name, list(getattr(cycle, name)))
    monkeypatch.setattr(cycle, "POOL_BY_SYMBOL", dict(cycle.POOL_BY_SYMBOL))
    monkeypatch.setattr(cycle, "INSTRUMENTS_FILE", tmp_path / "instruments_meta.json")
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    calls = []
    monkeypatch.setattr(cycle, "okx_json", lambda *a: calls.append(a) or {})
    assert not cycle.refresh_universe(now=NOW / 1000)
    assert not cycle.refresh_universe(now=NOW / 1000 + 7 * 3600)
    assert calls == []  # 一次都不拉
    assert "动态筛选已关闭" in (tmp_path / "auto_trade.log").read_text(encoding="utf-8")


def test_apply_universe_freezes_active_to_core_only(monkeypatch):
    # r4.0：缓存里的 active 名单只取核心池；之前筛进来的非核心标的留在池子里 active=False，只防护、不开新仓
    inst, ticks = _rows()
    inst.append(_inst("TRX", "1", ct=1000, lot=0.1, tick=0.00001))
    ticks.append(_tick("TRX", 0.25, 5e8))
    extras = {**EXTRAS, "crypto": ["TRX", "TON", "PEPE", "LOWLEV", "BABY", "GONE", "BIGMIN"]}
    cache, _ = universe.build(inst, ticks, CORE, extras, PARAMS, NOW)
    assert "TRX" in cache["active"]["crypto"]  # 缓存里候选还是 active
    for name in ("POOL_STOCKS", "POOL_CRYPTO", "POOL"):
        monkeypatch.setattr(cycle, name, list(getattr(cycle, name)))
    monkeypatch.setattr(cycle, "POOL_BY_SYMBOL", dict(cycle.POOL_BY_SYMBOL))
    cycle._apply_universe(cache)
    by = {s["symbol"]: s for s in cycle.POOL}
    assert {s["symbol"] for s in cycle._active(cycle.POOL_CRYPTO)} <= {s["symbol"] for s in cycle._CORE_CRYPTO}
    assert {s["symbol"] for s in cycle._active(cycle.POOL_STOCKS)} <= {s["symbol"] for s in cycle._CORE_STOCKS}
    assert by["TRX"]["active"] is False and by["TRX"]["extra"]  # 只防护、不开新仓
    assert by["BTC"]["active"] is True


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
    assert cycle.POOL_MAX_PER_MARKET == 8   # r4.0：24 → 8，固定 8+8 核心池


# ── r3.8 审查修正 ───────────────────────────────────────────────────────────────────

def test_okx_source_resolves_candidates():
    from pa_agent.data import okx_source as osrc
    assert osrc.resolve_inst("ADA") == "ADA-USDT-SWAP" and osrc.resolve_inst("AAPL-USDT") == "AAPL-USDT-SWAP"
    assert osrc.resolve_inst("SOXL") == "SOXL-USDT-SWAP" and osrc.resolve_inst("SUI-USDT-SWAP") == "SUI-USDT-SWAP"
    assert osrc.resolve_inst("bad sym!") is None


def test_rules_engine_fetches_a_candidate_through_the_cli(monkeypatch):
    # 审查发现：K 线数据源只认核心池 16 个，候选标的全部 Unsupported symbol。这里走真的取数路径（只把 okx CLI 打桩）
    import json as _json
    from types import SimpleNamespace as NS
    from pa_agent.data import okx_source as osrc
    import pa_rules_run
    seen = []

    def fake_run(cmd, capture_output=True, text=True, timeout=60):
        seen.append(cmd)
        n = int(cmd[cmd.index("--limit") + 1])
        rows = [[str(1_800_000_000_000 - i * 900_000), "1.0", "1.01", "0.99", str(1.0 + 0.001 * ((i % 7) - 3)),
                 "1000", "0", "0", "0" if i == 0 else "1"] for i in range(n)]
        return NS(stdout=_json.dumps(rows), returncode=0, stderr="")

    monkeypatch.setattr(osrc, "subprocess", NS(run=fake_run))
    monkeypatch.setattr(osrc, "shutil", NS(which=lambda cli: "/usr/bin/okx"))
    res = pa_rules_run.run(["ADA:0.0001"], timeframe="15m", bars=100)
    assert seen and seen[0][4] == "ADA-USDT-SWAP"
    assert "Unsupported" not in (res[0].get("reason") or "")


def test_dropped_candidates_stay_in_the_pool_but_take_no_new_entries():
    inst, ticks = _rows()
    first, _ = universe.build(inst, ticks, CORE, EXTRAS, PARAMS, NOW)
    st, cr = universe.pools(first, _core(["SOXL", "TSLA"]), _core(["BTC", "ETH"]), {"stocks": [], "crypto": []})
    by = {s["symbol"]: s for s in st + cr}
    assert {"MSFT", "AMZN", "SUI", "ADA"} <= set(by)                         # 名单删了：缓存里有的照样防护
    assert not any(by[x]["active"] for x in ("MSFT", "AMZN", "SUI", "ADA"))    # 但不再开新仓
    assert {s["symbol"] for s in st} >= {"MSFT"} and "MSFT" not in {s["symbol"] for s in cr}   # 股票还在股票池


def test_cache_path_is_isolated_in_tests():
    import os
    assert str(cycle.INSTRUMENTS_FILE) == os.environ["PA_UNIVERSE_FILE"]
    assert "/home/hatch" not in str(cycle.INSTRUMENTS_FILE)


def test_all_positions_is_one_account_query(monkeypatch):
    calls = []
    rows = [{"instId": "SOL-USDT-SWAP", "posSide": "long", "pos": "2", "margin": "10", "cTime": "1", "avgPx": "100"},
            {"instId": "ZZZ-USDT-SWAP", "posSide": "long", "pos": "1", "margin": "5"},     # 不在池子里
            {"instId": "BTC-USDT-SWAP", "posSide": "short", "pos": "0", "margin": "0"}]    # 已平
    monkeypatch.setattr(cycle, "okx_json", lambda *a: calls.append(a) or rows)
    out = cycle.all_positions()
    assert len(calls) == 1 and [p["inst"] for p in out] == ["SOL-USDT-SWAP"] and out[0]["margin"] == 10.0
    monkeypatch.setattr(cycle, "okx_json", lambda *a: {})
    assert cycle.all_positions() is None


def test_fallback_guard_set_is_bounded(monkeypatch, tmp_path):
    import json as _json
    extra = [{"symbol": x, "inst": f"{x}-USDT-SWAP", "long_margin": 100.0, "short_margin": 50.0, "ct_val": 1.0,
              "lot_sz": 0.1, "tick_sz": 0.001, "extra": True, "active": False} for x in ("TRX", "TON")]
    crypto = [dict(s) for s in cycle.POOL_CRYPTO] + extra
    monkeypatch.setattr(cycle, "POOL_CRYPTO", crypto)
    monkeypatch.setattr(cycle, "POOL", list(cycle.POOL_STOCKS) + crypto)
    state = tmp_path / "trade_state.json"
    state.write_text(_json.dumps({"positions": {"TON-USDT-SWAP|long": {"sz": 1}}}), encoding="utf-8")
    monkeypatch.setattr(cycle.trade_guard, "STATE_FILE", state, raising=False)
    monkeypatch.setattr(cycle, "_load_pending", lambda: {})
    monkeypatch.setattr(cycle, "_load_range", lambda: {})
    g = cycle._fallback_guard_insts()
    assert "TON-USDT-SWAP" in g and "TRX-USDT-SWAP" not in g and "BTC-USDT-SWAP" in g   # 被挑掉但有系统仓的照样管


def test_too_close_has_a_float_tolerance():
    assert not bridge.too_close_to_stop(100.0, 99.7, 0.003)                  # 正好 0.3%：不算太近
    assert bridge.too_close_to_stop(100.0, 99.75, 0.003)


def test_category_is_strict_for_stocks_and_lenient_for_crypto():
    inst, ticks = _rows()
    inst = [dict(r, instCategory="") if r["instId"] in ("SUI-USDT-SWAP", "SOXL-USDT-SWAP", "MSFT-USDT-SWAP") else r
            for r in inst]
    cache, _ = universe.build(inst, ticks, CORE, EXTRAS, PARAMS, NOW)
    assert "SUI" in cache["active"]["crypto"]                                 # 交易所没给品类的币照样认
    assert "MSFT" not in cache["active"]["stocks"]                            # 股票必须是品类 3
    st, cr = universe.pools(cache, _core(["SOXL", "TSLA"]), _core(["BTC", "ETH"]), EXTRAS)
    assert [s["symbol"] for s in st].count("SOXL") == 1 and "SOXL" not in {s["symbol"] for s in cr}   # 不会重复进池
