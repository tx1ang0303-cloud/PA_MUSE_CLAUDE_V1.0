"""2026-11-30 r3.2：分段止损（三段碰价就平，位置按 ATR 和结构位动态定）、分段止盈（三段）。
用户原话：“止损还是分三段吧”“保留三段碰价就平，但是这三段应该是根据实际情况动态的”“止盈也是分段的吧，保证盈利
最大化和安全性”“当然要结合k线状态和成交量”。
r3.14（用户 2026-11-30“两边同时挂单”）：区间两头都挂，r3.2 的“只挂一边”取消；方向偏向只记进 side_pick 供分析。"""
from __future__ import annotations

import math
from types import SimpleNamespace as B

import brooks_rules as br
from test_r30_range import _frame, _rows, pa  # noqa: F401  （pa 是 fixture）


# ── 止损分段 ───────────────────────────────────────────────────────────────────────

def test_wide_stop_gets_two_inner_stages():
    # 止损距离 2 个 ATR：第一段在一半处（= 1 个 ATR），第二段在第一段和结构止损中间
    assert br.stop_stages(True, 100.0, 98.0, 1.0, (), 0.01) == [99.0, 98.5]
    assert br.stop_stages(False, 100.0, 102.0, 1.0, (), 0.01) == [101.0, 101.5]
    # 止损距离 3 个 ATR：第一段在一半处（1.5 个 ATR，比 1 个 ATR 远）
    assert br.stop_stages(True, 100.0, 97.0, 1.0, (), 0.01) == [98.5, 97.75]


def test_tight_stop_relative_to_volatility_gets_fewer_stages():
    assert br.stop_stages(True, 100.0, 98.8, 1.0, (), 0.01) == []        # 1.2 个 ATR：前两段放不下，只有结构止损
    assert br.stop_stages(True, 100.0, 98.6, 1.0, (), 0.01) == [99.0]    # 1.4 个 ATR：只放得下一段
    assert br.stop_stages(True, 100.0, 99.0, 0.0, (), 0.01) == [99.5, 99.25]   # 没有 ATR：按止损距离的三分之一当波动


def test_stages_move_to_structure_and_ignore_noise():
    # 默认第一段在 99.0，附近 98.92 有支撑：挪到支撑外一跳 98.91；第二段在 98.91 和 98.0 中间
    assert br.stop_stages(True, 100.0, 98.0, 1.0, (98.92,), 0.01) == [98.91, 98.45]
    # 离入场价不到 1 个 ATR 的结构位（插针范围）不用
    assert br.stop_stages(True, 100.0, 98.0, 1.0, (99.6,), 0.01) == [99.0, 98.5]
    # 做空：阻力 101.1 在默认位置 101.0 附近，挪到阻力外一跳 101.11
    assert br.stop_stages(False, 100.0, 102.0, 1.0, (101.1,), 0.01)[0] == 101.11


def test_stage_prices_are_strictly_between_entry_and_stop():
    for long in (True, False):
        for r in (0.5, 0.9, 1.3, 2.0, 2.7, 4.0):
            stop = 100.0 - r if long else 100.0 + r
            st = br.stop_stages(long, 100.0, stop, 0.6, (99.2, 98.7, 100.8, 101.3), 0.01)
            assert len(st) <= 2
            for px in st:
                assert (stop < px < 100.0) if long else (100.0 < px < stop)
                assert abs(px - 100.0) >= 0.6 - 0.011            # 离入场价至少 1 个 ATR（取整误差一跳）
            assert st == sorted(st, reverse=long)               # 离入场价近的在前
    assert br.stop_stages(True, 100.0, 101.0, 1.0) == [] and br.stop_stages(True, 0, 1.0, 1.0) == []


def test_tp_ladder():
    assert br.tp_ladder(True, 100.0, (101.0, 102.0, 103.0)) == [101.0, 102.0, 103.0]
    assert br.tp_ladder(True, 100.0, (101.0, 100.5, 103.0)) == [101.0, 103.0]
    assert br.tp_ladder(False, 100.0, (99.0, None, 98.0, 97.0, 96.0)) == [99.0, 98.0, 97.0]
    assert br.tp_ladder(True, 100.0, (99.0,)) == []


# ── 区间方向偏向只记录、两头都挂（r3.14）────────────────────────────────────────────────

def test_volume_balance_and_bias():
    vb = br.volume_balance([B(open=1, close=2, volume=3.0), B(open=2, close=1, volume=1.0)])
    assert vb["ratio"] == 3.0
    assert br.range_side_bias("neutral", vb)[0] == 1 and br.range_side_bias("bearish", vb)[0] == 0
    assert br.range_side_bias("bearish", br.volume_balance([B(open=2, close=1, volume=1.0)]))[0] == -2
    assert br.volume_balance([B(open=1, close=2, volume=1.0)])["ratio"] == math.inf
    assert br.volume_balance([])["ratio"] is None and br.range_side_bias("neutral", {"ratio": None})[0] == 0


def test_range_single_side_only_on_strong_trend(pa):  # noqa: F811
    # r3.21（用户“区间内多空双吃”）：弱偏向（|score|<=1）仍两头双吃，只有强趋势（|score|=2，§2.3 方向与成交量都偏
    # 同一边）才只挂顺势腿。score = 方向±1 + 成交量±1。
    pa["dir"], pa["vb"] = "neutral", 1.5                 # 只有成交量偏多：score 1（弱）→ 仍双吃
    res = br.decide_range(_frame(_rows()), 0.01)
    assert list(res["plans"]) == ["long", "short"] and res["range"]["side_pick"]["score"] == 1
    pa["dir"], pa["vb"] = "bullish", 1.5                 # 方向 + 成交量都偏多：score 2（强趋势）→ 只挂多
    res = br.decide_range(_frame(_rows()), 0.01)
    assert list(res["plans"]) == ["long"] and res["range"]["side_pick"]["score"] == 2
    assert res["range"]["side_pick"]["pick"] == "long" and "有方向偏向" in res["reason"]
    pa["dir"], pa["vb"] = "bearish", 0.5                 # 方向 + 成交量都偏空：score −2 → 只挂空
    res = br.decide_range(_frame(_rows()), 0.01)
    assert list(res["plans"]) == ["short"] and res["range"]["side_pick"]["score"] == -2


def test_range_keeps_the_placeable_side_even_against_the_bias(pa):  # noqa: F811
    # r3.14：现价在上沿挂单价上面，空单挂不了（只做挂单会吃单）；剩下的多单照挂——不再因为近端偏空就不逆着做
    pa["dir"] = "bearish"
    res = br.decide_range(_frame(_rows(last=(100.6, 100.95, 100.5, 100.88))), 0.01)   # r3.19：现价 100.88 在上沿挂单价 100.84（8%）之上
    assert res["outcome"] == "trade" and list(res["plans"]) == ["long"]
    assert "不逆着做" not in res["reason"] and "本轮不挂空单" in res["reason"]
