"""2026-11-30 r3.2 发布前整体技术审查的修正（用户：“发布前需要整体技术审查完”“审查好也要记得修复”）。
三份独立审查（防护与止损止盈、周期与历史数据、引擎与下单命令）查出的问题，每条一个测试。所有 OKX / 网络调用都打桩。"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import brooks_rules as br
import market_history as mh
import pa_agent_bridge_live_soxl as bridge
from test_r32_history_closed import SUNDAY, TUE_0330, _trade, rsb  # noqa: F401  （rsb 是 fixture）
from test_r32_staged_exits import FakeEx, INST, OPEN_FILL, POS3, _plan_state, _rec, _wire, tg  # noqa: F401


# ── 防护 ──────────────────────────────────────────────────────────────────────────────

def test_record_belongs_to_the_position_by_open_time(tg):  # noqa: F811
    rec = {"entry": 100.0, "ctime": 1000}
    assert tg._rec_for(rec, {"cTime": 1000, "avgPx": 100.0}) is rec
    assert tg._rec_for(rec, {"cTime": 9000, "avgPx": 100.0}) == {}               # 同价位的新仓：不用旧记录
    assert tg._rec_for({"entry": 100.0}, {"cTime": 9000, "avgPx": 101.0}) == {"entry": 100.0}   # 旧格式按入场价
    assert tg._rec_for({"entry": 100.0}, {"cTime": 9000, "avgPx": 103.0}) == {}


def test_new_position_does_not_inherit_old_breakeven(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL], price=100.2,
                algos=[{"algoId": "att", "posSide": "long", "slTriggerPx": "98.0", "sz": "3", "state": "live",
                        "tag": "", "cTime": "900"}])
    _wire(monkeypatch, tg, ex)
    _plan_state(tg)
    st = tg.load_state()
    st["positions"] = {f"{INST}|long": {"instId": INST, "posSide": "long", "entry": 100.0, "ctime": 1000 - 600000, "sz": 3,
                                        "sl": 100.0, "tp1": 101.0, "tp2": 102.0, "tp3": 103.0,
                                        "breakeven": True, "tp_done": 1}}   # 上一笔仓保本后的记录
    tg.save_state(st)
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)
    assert ex.tps == [[(101.0, 1.0), (102.0, 1.0), (103.0, 1.0)]]                    # TP1 照挂，不当成已成交
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert not rec["breakeven"] and rec["tp_done"] == 0 and rec["ctime"] == 1000.0 and rec["stages_placed"]


def test_missing_stop_beyond_price_closes_instead_of_looping(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[dict(POS3, pos="1")], fills=[OPEN_FILL], price=100.5)
    _wire(monkeypatch, tg, ex)
    closed = []
    monkeypatch.setattr(tg, "close_position_market", lambda inst, side, log: closed.append(side) or True)
    _rec(tg, sl=101.0, breakeven=True, locked=True, tp_done=2, ctime=1000)          # 锁利后止损单没了，现价已跌破 101
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)
    assert closed == ["long"] and not [c for c in ex.placed if "--slTriggerPx" in c]


def test_lock_falls_back_to_breakeven_when_tp1_is_above_price(monkeypatch, tg):  # noqa: F811
    legs = [{"algoId": "s3", "posSide": "long", "slTriggerPx": "98.0", "sz": "1", "state": "live", "tag": "CLI",
             "cTime": "2000"}]
    fills = [OPEN_FILL, {"posSide": "long", "side": "sell", "ts": "3000", "fillPx": "101"},
             {"posSide": "long", "side": "sell", "ts": "3100", "fillPx": "102"}]
    ex = FakeEx(positions=[dict(POS3, pos="1")], fills=fills, algos=legs, price=100.6)
    _wire(monkeypatch, tg, ex)
    _rec(tg, ctime=1000)
    tg.protect_profits(INST, lambda m: None, 0.01)
    assert ex.sls() == [(100.1, 1.0)]                                                 # TP1 101 在现价上方：先保本（r3.11 保本价加手续费 0.1%）
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["breakeven"] and not rec.get("locked") and rec["tp_done"] == 2


def test_legs_present_but_no_record_gets_a_record(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL],
                algos=[{"algoId": "s", "posSide": "long", "slTriggerPx": "98.0", "sz": "3", "state": "live", "tag": "CLI"}],
                orders=[{"ordId": "t1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "101",
                         "sz": "1", "state": "live"}])
    _wire(monkeypatch, tg, ex)
    _plan_state(tg)
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["tp1"] == 101.0 and rec["tp3"] == 103.0 and rec["ctime"] == 1000.0 and not ex.placed


def test_breakeven_price_is_on_tick_and_needs_all_extra_legs_cancelled(monkeypatch, tg):  # noqa: F811
    legs = [{"algoId": a, "posSide": "long", "slTriggerPx": px, "sz": "1", "state": "live", "tag": "CLI",
             "cTime": "2000"} for a, px in (("s1", "99.0"), ("s3", "98.0"))]
    pos = dict(POS3, pos="2", avgPx="100.16666666666667")
    fills = [OPEN_FILL, {"posSide": "long", "side": "sell", "ts": "3000", "fillPx": "101"}]
    ex = FakeEx(positions=[pos], fills=fills, algos=legs, price=101.2)
    _wire(monkeypatch, tg, ex)
    _rec(tg, entry=100.16666666666667, ctime=1000)
    real = ex.okx

    def flaky(*args, timeout=60):   # 撤其余段失败
        if args[:3] == ("swap", "algo", "cancel"):
            ex.calls.append(args)
            return False, "50001"
        return real(*args, timeout=timeout)
    monkeypatch.setattr(tg, "_okx", flaky)
    tg.protect_profits(INST, lambda m: None, 0.01)
    amend = [c for c in ex.calls if c[:3] == ("swap", "algo", "amend") and "--newSlTriggerPx" in c][0]
    assert amend[amend.index("--newSlTriggerPx") + 1] == "100.27"                   # 按 tick 取整（多单往上；r3.11 保本价加手续费 0.1%）
    # P1-1（r3.24 审计）：目标段已 amend 成保本价+全仓 → 这笔已在保本，即使其余段没撤干净也必须记 breakeven；残留的更松段
    # 由下一轮 reconcile_algos 撤掉（原来不记会被 _resize_sl_legs 把持仓重分回旧亏损段、保本被放松）。
    assert tg.load_state()["positions"][f"{INST}|long"].get("breakeven") is True


def test_tp_fill_tolerance_allows_slippage(tg):  # noqa: F811
    tg._FILLS_CACHE[INST] = [{"posSide": "long", "side": "sell", "ts": "3000", "fillPx": "100.94"}]
    rec = {"entry": 100.0, "tp1": 101.0, "tp2": 102.0, "tp3": 103.0}
    assert tg._tp_done(INST, "long", {"cTime": 1000, "avgPx": 100.0}, rec) == 1     # 条件单止盈滑点 0.06%
    tg._FILLS_CACHE[INST] = [{"posSide": "long", "side": "sell", "ts": "3000", "fillPx": "99.0"}]
    assert tg._tp_done(INST, "long", {"cTime": 1000, "avgPx": 100.0}, rec) == 0     # 止损段不算


def test_small_position_waits_for_stages(monkeypatch, tg):  # noqa: F811
    one = dict(POS3, pos="1")
    ex = FakeEx(positions=[one], fills=[OPEN_FILL], price=100.2,
                algos=[{"algoId": "s", "posSide": "long", "slTriggerPx": "98.0", "sz": "1", "state": "live", "tag": "CLI"}],
                orders=[{"ordId": "t1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "101",
                         "sz": "1", "state": "live"}])
    _wire(monkeypatch, tg, ex)
    _rec(tg, sz=1, stages_placed=False, ctime=1000)
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)
    assert not ex.placed and not tg.load_state()["positions"][f"{INST}|long"]["stages_placed"]   # 1 张分不出：先等
    ex.positions = [dict(POS3)]                                                      # 区间单又成交到 3 张
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)
    assert ex.sls() == [(99.0, 1.0), (98.5, 1.0), (98.0, 1.0)]


def test_user_adding_to_a_system_position_makes_it_manual(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL])
    _wire(monkeypatch, tg, ex)
    tg.mark_owned(INST, "long", 1000, "trigger", 3.0)
    assert tg.position_owner(INST, {"posSide": "long", "pos": 3.0, "cTime": 1000, "avgPx": 100.0}) == "system"
    assert tg.position_owner(INST, {"posSide": "long", "pos": 5.0, "cTime": 1000, "avgPx": 100.0}) == "manual"


# ── 周期 ──────────────────────────────────────────────────────────────────────────────

def test_cap_and_correlation_hold_within_one_round(monkeypatch, rsb):  # noqa: F811
    monkeypatch.setattr(cycle, "MAX_SYMBOLS_PER_MARKET", 3)   # r3.8 起 5 个；这里验证同一轮内上限和相关组（按原来 3 个的数据）
    placed = []
    monkeypatch.setattr(cycle, "place_rule_trigger",
                        lambda sym, st, reserved=0.0: placed.append(sym["symbol"]) or ("A%d" % len(placed), 12.5))
    res = [_trade("stocks1h", symbol=s) for s in ("SOXL", "TQQQ", "TSLA", "PLTR", "MSTR")]
    cycle.register_rule_setups(res, now=SUNDAY.timestamp())
    assert placed == ["SOXL", "TSLA", "PLTR"]     # TQQQ 和 SOXL 同组；第 4 个（MSTR）超上限
    log = (rsb / "auto_trade.log").read_text(encoding="utf-8")
    assert "同一相关组的 SOXL 已经在做" in log and "合计上限" in log


def test_closed_triggers_are_cancelled_before_the_breaker(monkeypatch, rsb, verified_trigger):  # noqa: F811
    verified_trigger("SOXL-USDT-SWAP", "A1", "long", 0, 1060000)
    cycle._save_pending({"SOXL-USDT-SWAP": {"symbol": "SOXL", "system": "stocks1h", "side": "long", "algo_id": "A1"},
                         "BTC-USDT-SWAP": {"symbol": "BTC", "system": "crypto", "side": "long", "algo_id": "A2"}})
    ran = []
    monkeypatch.setattr(cycle, "run", lambda cmd, timeout=300: ran.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    cycle.cancel_due_closed_triggers(SUNDAY)                                         # 周日：还能做，不撤
    assert not ran
    cycle.cancel_due_closed_triggers(TUE_0330)                                       # 离正股开始交易 30 分钟：撤
    assert set(cycle._load_pending()) == {"BTC-USDT-SWAP"} and "A1" in ran[0]
    src = (cycle.Path(cycle.__file__)).read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    assert body.index("cancel_due_closed_triggers()") < body.index("breaker_status")


def test_trigger_check_cancels_even_when_listing_fails(monkeypatch, rsb):  # noqa: F811
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: None)
    cancelled = []
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: cancelled.append(why) or True)
    st = {"symbol": "SOXL", "system": "stocks1h", "side": "long", "algo_id": "A1", "stop": 38.2, "expires": 9e12}
    sym = cycle.POOL_BY_SYMBOL["SOXL"]
    assert cycle._check_trigger_order("SOXL-USDT-SWAP", st, sym, TUE_0330.timestamp(), TUE_0330) == "drop"
    assert cycle._check_trigger_order("SOXL-USDT-SWAP", st, sym, SUNDAY.timestamp(), SUNDAY) == "keep"
    assert len(cancelled) == 1


def test_premarket_leftover_is_flattened(monkeypatch, rsb):  # noqa: F811
    t_pre = datetime(2026, 12, 1, 9, 20, tzinfo=timezone.utc).timestamp() * 1000     # 周二 04:20 美东（盘前）成交的
    t_reg = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc).timestamp() * 1000     # 周二 10:00 美东（常规时段）
    pos = {"SOXL-USDT-SWAP": [{"posSide": "long", "pos": 1.0, "cTime": t_pre}],
           "TSLA-USDT-SWAP": [{"posSide": "long", "pos": 1.0, "cTime": t_reg}]}
    monkeypatch.setattr(cycle, "positions", lambda inst: pos.get(inst, []))
    monkeypatch.setattr(cycle, "_owner", lambda inst, q: "system")
    closed = []
    monkeypatch.setattr(cycle.trade_guard, "close_position_market", lambda inst, side, log: closed.append(inst) or True)
    cycle.flatten_closed_stock_trend(datetime(2026, 12, 1, 9, 25, tzinfo=timezone.utc))   # 04:25 美东
    assert closed == ["SOXL-USDT-SWAP"]
    closed.clear()
    cycle.flatten_closed_stock_trend(datetime(2026, 12, 1, 15, 5, tzinfo=timezone.utc))    # 10:05：常规时段不收尾
    assert closed == []


def test_trigger_fill_bigger_than_planned_is_mixed(monkeypatch, rsb):  # noqa: F811
    mixed, owned = [], []
    monkeypatch.setattr(cycle.trade_guard, "mark_mixed", lambda *a: mixed.append(a))
    monkeypatch.setattr(cycle.trade_guard, "mark_owned", lambda *a: owned.append(a))
    st = {"symbol": "SOL", "side": "long", "sz": 2.0}
    cycle._claim_trigger_fill("SOL-USDT-SWAP", st, {"posSide": "long", "pos": 5.0, "cTime": 1000.0}, 2, 990, 1000)
    assert mixed and not owned                                                        # 并进了用户的手动仓
    cycle._claim_trigger_fill("SOL-USDT-SWAP", st, {"posSide": "long", "pos": 2.0, "cTime": 2000.0}, 2, 1990, 2000)
    assert owned == [("SOL-USDT-SWAP", "long", 2000.0, "trigger", 2.0)]


def test_range_fills_in_the_missing_side_keeping_the_resting_one(monkeypatch, rsb):  # noqa: F811
    from test_r30_range import OS, PLAN_L, PLAN_S, RANGE
    calls = {"placed": [], "cancelled": []}
    monkeypatch.setattr(cycle, "place_range_order", lambda sym, plan, reserved=0.0, weight=1.0: (
        calls["placed"].append(plan["order_direction"]) or ("O9", 25.0)))
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: calls["cancelled"].append(why) or True)
    monkeypatch.setattr(cycle, "_range_foreign", lambda inst, st, held, orders: (None, False))
    monkeypatch.setattr(cycle, "_sync_range", lambda inst, st, now: ({}, []))
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst, hours=2: 0)
    cycle._save_range({"SOXL-USDT-SWAP": {"symbol": "SOXL", "inst": "SOXL-USDT-SWAP",
                                          "orders": {"short": dict(OS)}, "filled": {}}})
    res = {"symbol": "SOXL", "outcome": "trade", "reason": "x",
           "plans": {"long": [dict(PLAN_L, range_tier="inner")], "short": [dict(PLAN_S, range_tier="inner")]},
           "range": dict(RANGE)}
    st = cycle.register_range_setups([res], now=1000.0)["SOXL-USDT-SWAP"]
    # r3.14（用户 2026-11-30“两边同时挂单”）：空单（反手）已挂着就原样保留，只补上缺的多单，不撤已挂的
    assert sorted(st["orders"]) == ["long", "short"] and calls["placed"] == ["做多"] and not calls["cancelled"]


# ── 引擎 ──────────────────────────────────────────────────────────────────────────────

def test_inner_stages_respect_min_stop_and_first_fraction():
    assert br.stop_stages(True, 100.0, 99.5, 0.2, (), 0.01) == [99.7, 99.6]          # 每段离入场价不小于 0.3%
    assert br.stop_stages(True, 100.0, 97.6, 1.0, (99.0,), 0.01) == [98.8, 98.2]     # 挪到结构位也不近于止损距离一半
    assert br.stop_stages(True, 100.0, 98.0, 1.0, (float("nan"), None, "x"), 0.01) == [99.0, 98.5]


def test_range_stages_stay_away_from_the_edge(monkeypatch):
    from test_r30_range import _frame, _rows
    monkeypatch.setattr(br, "volume_balance", lambda bars, n=20: {"up": 1, "down": 1, "ratio": 1.0})
    from pa_agent.ai import decision_nodes as dn
    from pa_agent.ai import market_features as mf
    from pa_agent.ai.decision_nodes import NodeFill, PreflightResult
    monkeypatch.setattr(dn, "judge_direction", lambda f: ("bullish", NodeFill("2.3", "是", "x", "K8-K1")))
    monkeypatch.setattr(dn, "judge_momentum_strength", lambda f, direction="neutral": NodeFill("2.5", "否", "x", "K8-K1"))
    monkeypatch.setattr(dn, "check_preflight_data", lambda f: PreflightResult(True, "ok", None))
    monkeypatch.setattr(dn, "judge_always_in", lambda f: NodeFill("2.4", "否", "", "K8-K1", branch=None))
    monkeypatch.setattr(mf, "compute_simple_market_features", lambda f, **k: SimpleNamespace(barbwire_candidate=False))
    lg = br.decide_range(_frame(_rows(), atr=0.3), 0.01)["plans"]["long"]           # 区间 99–101，ATR 0.3；两档 list
    for plan in lg:
        for px in plan["stop_stages"]:
            assert px <= 99.0 - 0.1 * 2.0 + 1e-9                                     # 两档前段止损都至少在下沿外 10% 区间高度
    assert lg[0]["expectancy_model"].startswith("一张结构止损")


def test_tp_ladder_drops_nan_and_non_positive():
    assert br.tp_ladder(True, 100.0, (float("nan"), 101.0, 102.0)) == [101.0, 102.0]
    assert br.tp_ladder(False, 1.0, (0.5, 0.0, -0.01)) == [0.5]


# ── 桥接 ──────────────────────────────────────────────────────────────────────────────

def test_parse_float_rejects_nan():
    assert bridge.parse_float("nan") is None and bridge.parse_float("inf") is None and bridge.parse_float("1.5") == 1.5


def test_leverage_is_verified_after_setting(monkeypatch):
    monkeypatch.setattr(bridge, "query_rows", lambda *a: [{"posSide": "long", "lever": "17"},
                                                         {"posSide": "short", "lever": "8"}])
    assert bridge.leverage_ok(INST, "long", "17") and not bridge.leverage_ok(INST, "long", "25")
    assert bridge.leverage_ok(INST, "short", "8")
    monkeypatch.setattr(bridge, "query_rows", lambda *a: None)
    assert not bridge.leverage_ok(INST, "long", "17")


def test_trigger_must_still_be_beyond_last_and_mark():
    assert bridge.trigger_side_ok("BTC-USDT-SWAP", True, 100.0, 99.5, mark=99.8) == (True, 99.8)
    assert not bridge.trigger_side_ok("BTC-USDT-SWAP", True, 100.0, 99.5, mark=100.1)[0]   # 标记价格已越过
    assert not bridge.trigger_side_ok("BTC-USDT-SWAP", False, 100.0, 99.9, mark=100.2)[0]  # 做空：现价已在下方
    assert bridge.trigger_side_ok("SOXL-USDT-SWAP", True, 40.0, 39.5) == (True, 39.5)     # 股票按最新成交价


def test_place_protection_verifies_each_stop_leg(monkeypatch):
    ex = FakeEx()
    real_run = ex.run_cmd

    def run(cmd):   # 交易所当场拒了 99.0 那段，但 CLI 退出码是 0
        if "--slTriggerPx" in cmd and cmd[cmd.index("--slTriggerPx") + 1] == "99.0":
            ex.placed.append(cmd)
            return True
        return real_run(cmd)
    monkeypatch.setattr(bridge, "run_cmd", run)
    monkeypatch.setattr(bridge, "query_rows", lambda *a: [dict(x) for x in ex.algos])
    monkeypatch.setattr(bridge, "place_tp_legs", lambda inst, side, levels, tick_sz=0.0: (True, "限价"))
    ok, how = bridge.place_protection(INST, "long", 9.0, 98.0, 101.0, 102.0, 1.0, execute=True, tick_sz=0.01,
                                      tp3=103.0, stages=[99.0, 98.5])
    assert ok and sorted(ex.sls()) == [(98.0, 3.0), (98.0, 3.0), (98.5, 3.0)]        # 没挂上的 3 张改挂到结构止损


# ── 历史数据 ──────────────────────────────────────────────────────────────────────────

def test_history_failure_is_remembered_and_okx_errors_count(monkeypatch):
    calls = []

    def get(url):
        calls.append(url)
        return {"code": "50011", "msg": "Too Many Requests", "data": []}
    now = time.time()
    s = mh.series("BTC", "BTC-USDT-SWAP", "1w", now=now, get=get)
    assert s["source"] == "none" and len(calls) == 1
    monkeypatch.setattr(mh, "_MEM", {})
    mh.series("BTC", "BTC-USDT-SWAP", "1w", now=now + 600, get=get)                  # 10 分钟后：不重拉
    assert len(calls) == 1
    monkeypatch.setattr(mh, "_MEM", {})
    mh.series("BTC", "BTC-USDT-SWAP", "1w", now=now + 3600, get=get)                 # 30 分钟后再试
    assert len(calls) == 2


def test_perp_fallback_is_cached(monkeypatch):
    now = time.time()
    perp = {"code": "0", "data": [[str(int(now * 1000) - i * 7 * 86400000), "1", "2", "0.5", "1.2", "0", "0", "0", "1"]
                                  for i in range(1, 30)]}
    calls = []

    def get(url):
        calls.append(url)
        if "yahoo" in url:
            raise OSError("blocked")
        return perp
    assert mh.series("SOXL", "SOXL-USDT-SWAP", "1w", now=now, get=get)["source"] == "okx-perp"
    monkeypatch.setattr(mh, "_MEM", {})
    n = len(calls)
    assert mh.series("SOXL", "SOXL-USDT-SWAP", "1w", now=now + 60, get=get)["source"] == "okx-perp"
    assert len(calls) == n                                                             # 缓存了，不重拉
    ctx = mh.htf_context("SOXL", "SOXL-USDT-SWAP", price=1.2, now=now + 60, get=get)
    assert "src_daily" not in ctx and ctx["src_weekly"] == "okx-perp"                 # 周线参考只用周线
