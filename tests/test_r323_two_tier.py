"""2026-12-01 r3.23 真·两档区间入场（用户定「开新 session 专门做」）：每边拆两档——内档(可靠,边缘往里 15%)、
边缘档(更好价,8%)。两档在交易所净成一个仓位，共享结构止损、共享 TP 阶梯（TP1 都在中线），由 guard 按仓位 avgPx
一致管理。核心状态机把每边 st["orders"][side] 从单个订单升级成各档的 list；混仓保护改成按「该边各档成交量之和」判定；
反手收尾仍按仓位走。仓位分配＝保底+边缘加码（内档整仓 RANGE_MARGIN_FACTOR、边缘档 RANGE_EDGE_TIER_WEIGHT 半仓）。
所有 OKX 调用都打桩。详尽的单档 / 状态机用例在 test_r30_range / test_r31_crypto_range。"""
from __future__ import annotations

from types import SimpleNamespace

import brooks_rules as br
import auto_trade_cycle as cycle
from test_r30_range import (  # noqa: F401  （ex / pa / placer / rsb 是 fixture）
    INST, OL, PLAN_L, PLAN_S, RANGE, SUN, _frame, _log, _rows, _st, ex, pa, placer, rsb)


# ── 规则引擎：每边产出内档 + 边缘档 ───────────────────────────────────────────────────────

def test_decide_range_gives_inner_and_edge_per_side(pa):
    # 干净宽区间：每边两档——内档 15%、边缘档 8%，两档 TP1 都在中线、共享结构止损
    pa["dir"] = "neutral"
    res = br.decide_range(_frame(_rows()), 0.01)
    assert res["outcome"] == "trade"
    lg, sh = res["plans"]["long"], res["plans"]["short"]
    assert [p["range_tier"] for p in lg] == ["inner", "edge"] and [p["range_tier"] for p in sh] == ["inner", "edge"]
    lg_in, lg_ed = lg
    # 区间 99–101：内档往里 15%（99.3）、边缘档 8%（99.16）；边缘档更靠边、价更好
    assert (lg_in["entry_price"], lg_ed["entry_price"]) == (99.3, 99.16)
    # 两档 TP1 都在中线、止损都在边缘外 20%（结构失效点，两档共享）
    assert lg_in["take_profit_price"] == lg_ed["take_profit_price"] == 100.0
    assert lg_in["stop_loss_price"] == lg_ed["stop_loss_price"] == 98.6
    # 内档 R:R≈1.0、边缘档≈1.5（更靠边、离止损更近）
    assert lg_in["rr"] < lg_ed["rr"]


def test_price_below_inner_keeps_only_the_edge_tier(pa):
    # 现价已跌破内档(15%，99.3)挂单价、但仍在边缘档(8%，99.16)之上：多头只剩边缘档，空头两档照旧
    pa["dir"] = "neutral"
    res = br.decide_range(_frame(_rows(last=(99.4, 99.5, 99.2, 99.25))), 0.01)
    assert res["outcome"] == "trade"
    assert [p["range_tier"] for p in res["plans"]["long"]] == ["edge"]       # 内档被「现价已越过」挡掉
    assert [p["range_tier"] for p in res["plans"]["short"]] == ["inner", "edge"]


# ── 挂单：两头各两档、边缘档半仓加码 ──────────────────────────────────────────────────────

def _res2(symbol="SOXL"):
    """两档 res：每边内档(整仓) + 边缘档(更靠边、加码)。"""
    return {"symbol": symbol, "outcome": "trade", "reason": "两档测试",
            "plans": {"long": [dict(PLAN_L, range_tier="inner"), dict(PLAN_L, range_tier="edge", entry_price=38.02)],
                      "short": [dict(PLAN_S, range_tier="inner"), dict(PLAN_S, range_tier="edge", entry_price=38.42)]},
            "range": dict(RANGE)}


def test_places_both_tiers_with_edge_at_half_weight(rsb, placer):
    # 空仓起步：两头各挂两档（共 4 张）；内档 weight 1.0（整仓）、边缘档 weight 0.5（加码半仓）
    st = cycle.register_range_setups([_res2()], now=1000.0)[INST]
    assert cycle.range_order_ids(INST) == {"O1", "O2", "O3", "O4"}
    assert [o["tier"] for o in st["orders"]["long"]] == ["inner", "edge"]
    assert [o["tier"] for o in st["orders"]["short"]] == ["inner", "edge"]
    # placer 记 (symbol, 方向, 入场价, 预留, weight)：下单顺序 长内、长边、空内、空边
    assert [c[1] for c in placer["placed"]] == ["做多", "做多", "做空", "做空"]
    assert [c[4] for c in placer["placed"]] == [1.0, 0.5, 1.0, 0.5]
    assert [c[2] for c in placer["placed"]] == [38.05, 38.02, 38.39, 38.42]


def test_reprices_one_tier_without_touching_the_other(rsb, placer):
    cycle.register_range_setups([_res2()], now=1000.0)
    # 只有内档挪动超过 10%（区间高 0.48 → 0.048）：内档撤了重挂，边缘档原样保留
    moved = {"long": [dict(PLAN_L, range_tier="inner", entry_price=38.12),
                      dict(PLAN_L, range_tier="edge", entry_price=38.02)],
             "short": [dict(PLAN_S, range_tier="inner"), dict(PLAN_S, range_tier="edge", entry_price=38.42)]}
    st = cycle.register_range_setups([dict(_res2(), plans=moved)], now=1900.0)[INST]
    assert [c[1] for c in placer["cancelled"]] == ["O1"]              # 只撤了长内档
    lg = {o["tier"]: o for o in st["orders"]["long"]}
    assert lg["inner"]["px"] == 38.12 and lg["edge"]["ord_id"] == "O2"    # 内档重挂、边缘档没动


# ── 对账：两档净成一个仓，按各档成交量之和认 ────────────────────────────────────────────

def _two_tier_state():
    cycle._save_range({INST: {"symbol": "SOXL", "inst": INST, "orders": {"long": [
        {"ord_id": "O1", "tier": "inner", "px": 38.05, "sl": 37.88, "margin": 25.0},
        {"ord_id": "O2", "tier": "edge", "px": 38.02, "sl": 37.88, "margin": 12.5}]}, "filled": {}}})


def test_both_tiers_fill_net_one_position_claimed_by_sum(rsb, ex, monkeypatch):
    # 内档成交 0.3 + 边缘档成交 0.2 → 仓位 0.5 正好是两档之和：认成一笔仓、不误判混仓、两档从挂单里清掉
    _two_tier_state()
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: {"O1": 0.3, "O2": 0.2}.get(oid, 0.0))
    ex["orders"] = []                                                 # 两档都不在挂单簿（都成交了）
    ex["pos"] = [{"posSide": "long", "pos": 0.5, "margin": 37.5, "cTime": 1.0}]
    cycle.manage_range_orders(now=SUN)
    st = _st()
    assert "long" in st["filled"] and not st.get("orders")           # 认成一笔仓、两档都清掉
    assert "混了别的仓" not in _log(rsb) and (INST, "long", 1.0, "range") in ex["owned"]


def test_edge_tier_scales_in_after_inner_without_being_flagged(rsb, ex, monkeypatch):
    # 内档已成交认领、边缘档随后成交把仓位放大 → 仍是这笔仓（scale-in），不被当手动加仓 / 混仓
    cycle._save_range({INST: {"symbol": "SOXL", "inst": INST,
                              "orders": {"long": [{"ord_id": "O2", "tier": "edge", "px": 38.02, "sl": 37.88}]},
                              "filled": {"long": {"at": 500.0, "entry": 38.05, "ord_id": "O1", "cTime": 1.0}}}})
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.2)  # 边缘档成交 0.2
    ex["orders"] = []
    ex["pos"] = [{"posSide": "long", "pos": 0.5, "cTime": 1.0}]       # 内 0.3 + 边 0.2 = 0.5，仓位放大
    cycle.manage_range_orders(now=SUN)
    st = _st()
    assert "long" in st["filled"] and not st.get("orders")           # 边缘档清掉、仓位仍按这笔算
    assert "混了别的仓" not in _log(rsb)


def test_position_bigger_than_both_tiers_sum_is_mixed(rsb, ex, monkeypatch):
    # 仓位远大于两档成交量之和：判为混了别的仓（手动单），撤出这个标的、不认领
    _two_tier_state()
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: {"O1": 0.3, "O2": 0.2}.get(oid, 0.0))
    monkeypatch.setattr(cycle.trade_guard, "mark_mixed", lambda *a, **k: None)
    ex["orders"] = []
    ex["pos"] = [{"posSide": "long", "pos": 2.0, "margin": 100.0, "cTime": 1.0}]   # 2.0 ≫ 两档之和 0.5
    cycle.manage_range_orders(now=SUN)
    assert "混了别的仓" in _log(rsb) and INST not in cycle._load_range()            # 判混仓、撤出标的、不认领


def test_tp1_done_drops_the_resting_edge_tier(rsb, ex, monkeypatch):
    # 内档成交(持仓)、边缘档还挂着；TP1 成交后把没成交的边缘档撤掉（免得保本止损就在自己入场价上被扫）
    cycle._save_range({INST: {"symbol": "SOXL", "inst": INST,
                              "orders": {"long": [{"ord_id": "O2", "tier": "edge", "px": 38.02, "sl": 37.88}]},
                              "filled": {"long": {"at": 500.0, "entry": 38.05, "ord_id": "O1", "cTime": 1.0}}}})
    ex["orders"] = [{"ordId": "O2", "accFillSz": "0"}]                # 边缘档还挂着、没成交
    ex["pos"] = [{"posSide": "long", "pos": 0.33, "cTime": 1.0}]
    ex["fill"] = 0.0
    monkeypatch.setattr(cycle, "_tp1_done", lambda inst, side: True)  # 这笔仓 TP1 已成交
    cycle.manage_range_orders(now=SUN)
    assert "O2" in [c[0] for c in ex["cancelled"]] and not _st().get("orders")      # 边缘档撤掉


# ── 护栏：同一轮两档同向挂单（走真实 guards_and_execute，不桩 place_range_order）─────────────────

def test_range_entry_allows_the_second_same_side_tier(monkeypatch, rsb):
    # 回归 r3.23 审查发现的致命 bug：内档挂上后、同一轮挂边缘档时，guards_and_execute 的「同向已有挂单」去重
    # 不能拦区间单，否则边缘档永远挂不上、两档退化成单档（桩掉 place_range_order 的测试发现不了，这里走真实护栏）。
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.004)
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    monkeypatch.setattr(cycle, "all_positions", lambda: [])
    monkeypatch.setattr(cycle, "usdt_avail", lambda: 1000.0)
    inner = {"ordId": "O1", "posSide": "long", "ordType": "post_only", "px": "38.05", "side": "buy"}
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [inner])     # 内档已挂着
    calls = []
    monkeypatch.setattr(cycle, "run", lambda cmd, timeout=300: calls.append(cmd) or
                        SimpleNamespace(returncode=0, stdout="RANGE_ORD_ID=O2\n", stderr=""))
    soxl = cycle.POOL_BY_SYMBOL["SOXL"]
    dec = {"order_direction": "做多", "entry_price": 38.02, "stop_loss_price": 37.88,
           "take_profit_price": 38.22, "trade_confidence": 60}
    r = cycle.guards_and_execute(soxl, dec, rsb / "d.json", 12.5, 6.25, "股-区间", range_entry=True)
    assert r is not None and "--range-entry" in calls[-1]           # 边缘档照挂，没被同向去重拦
    # 非区间单（确认 / 规则单）同向已有挂单仍被拦——去重只对区间单豁免
    assert cycle.guards_and_execute(soxl, dec, rsb / "d.json", 12.5, 6.25, "股-确认") is None
    assert "已有同向挂单" in _log(rsb)
