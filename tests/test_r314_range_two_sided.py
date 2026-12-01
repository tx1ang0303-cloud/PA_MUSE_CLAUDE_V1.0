"""2026-11-30 r3.14（用户“两边同时挂单”）：区间两头同时挂——放开 r3.2 的「每标的同一时间只做一个方向」。
下沿挂多、上沿挂空同时在场；强推 / 放量冲边的那一边仍不挂；到对面边缘旧仓止盈、反手单成交，往复。
三个核心闸：brooks_rules.decide_range 不再按偏向挑一边；guards_and_execute 区间单恢复 r3.0 反手豁免；
_place_range_sides 两头各自独立挂。详尽用例在 test_r30_range / test_r31_crypto_range / test_r32_stages，
这里做版本汇总。所有 OKX 调用都打桩。"""
from __future__ import annotations

import brooks_rules as br
import auto_trade_cycle as cycle
from test_r30_range import (  # noqa: F401  （pa / rsb / ex / placer 是 fixture）
    INST, SUN, _frame, _res, _rows, _st, _state, _log, ex, pa, placer, rsb)


def test_signal_keeps_both_sides_but_still_fades_pushes(pa):
    # 没有强推 / 放量冲边：两头都挂，方向偏向只记进 side_pick（不再据此丢边）
    res = br.decide_range(_frame(_rows()), 0.01)
    assert res["outcome"] == "trade" and sorted(res["plans"]) == ["long", "short"]
    assert res["range"]["side_pick"]["pick"] == "both"
    # §2.3 方向 + §2.5 惯性强（强推朝上沿冲）：上沿先不挂空，只留多（强突破不去接，过滤照旧）
    pa["dir"], pa["mom"] = "bullish", "是"
    res = br.decide_range(_frame(_rows()), 0.01)
    assert list(res["plans"]) == ["long"] and "强推不去接" in res["reason"]


def test_register_places_both_sides_from_flat(rsb, placer):
    # 空仓起步：下沿多、上沿空两头都挂；第二边的预留算上第一边的保证金（总额度不超、每日风险也各算一次）
    st = cycle.register_range_setups([_res()], now=1000.0)[INST]
    assert cycle.range_order_ids(INST) == {"O1", "O2"} and set(st["orders"]) == {"long", "short"}
    assert [c[1] for c in placer["placed"]] == ["做多", "做空"] and placer["placed"][1][3] == 25.0


def test_reversal_closes_the_older_side_and_leaves_the_new_one(rsb, ex):
    # 两头先后都成交（多先、空后）：反手收尾平掉先开的多单，留下反手的空单——用户的“空单成交就平掉多单”，往复
    _state({}, {"long": {"at": SUN - 3600, "entry": 38.05}, "short": {"at": SUN - 60, "entry": 38.39}})
    ex["pos"] = [{"posSide": "long", "pos": 0.33, "margin": 12.5, "cTime": 1000.0},
                 {"posSide": "short", "pos": 0.33, "margin": 12.5, "cTime": 2000.0}]
    cycle.manage_range_orders(now=SUN)
    assert ex["closed"] == ["long"] and list(_st()["filled"]) == ["short"]
    assert "反手：空单已成交，平掉先开的多单" in _log(rsb)


def test_narrow_range_keeps_only_the_favoured_side(pa):
    # r3.16 窄区间退单边 + r3.20 偏向退单边：窄区间 或 有方向偏向 → 只挂占优一边；干净无偏向的宽区间才两头都挂
    pa["dir"] = "bullish"                                       # §2.3 近端偏多 → 有偏向 → 只挂多（宽窄都如此）
    narrow = br.decide_range(_frame(_rows(squeeze=0.6)), 0.01)  # 窄 + 偏多
    assert narrow["outcome"] == "trade" and list(narrow["plans"]) == ["long"]
    assert narrow["range"]["side_pick"]["pick"] == "long"
    pa["dir"] = "neutral"                                       # 干净无偏向的宽区间才两头都挂
    wide = br.decide_range(_frame(_rows()), 0.01)              # 高度 4.0 ATR、中性 → 两头挂
    assert sorted(wide["plans"]) == ["long", "short"] and wide["range"]["side_pick"]["pick"] == "both"
