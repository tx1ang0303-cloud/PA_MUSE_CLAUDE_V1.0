"""2026-11-30 r3.11 浮盈保护。用户原话：“现在是否盈利最大化，之前MSTR利润回吐了”“不但要看亏损可控，收益也要可观才行”。
系统单按这笔仓到过的最高浮盈挪止损（只紧不松）：到过止损距离的 0.7 倍 → 保本价加手续费；到过 1 倍以上 → 至少锁住最高浮盈的
一半；锁利 / 突破保护以后也照样跟。手动仓的浮盈保护门槛按杠杆算。所有交易所调用都打桩。"""
from __future__ import annotations

from test_r32_staged_exits import INST, OPEN_FILL, POS3, FakeEx, _rec, _wire, tg  # noqa: F401  （tg 是 fixture）

LEGS = [{"algoId": a, "posSide": "long", "slTriggerPx": px, "sz": "1", "state": "live", "tag": "CLI", "cTime": "2000"}
        for a, px in (("s1", "99.0"), ("s2", "98.5"), ("s3", "98.0"))]


def _setup(monkeypatch, tg, price):  # noqa: F811
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL], algos=LEGS, price=price)
    _wire(monkeypatch, tg, ex)
    _rec(tg)                                   # 入场 100，结构止损 98（止损距离 2），TP1 101 / TP2 102 / TP3 103
    return ex


def _sl(tg):
    return tg.load_state()["positions"][f"{INST}|long"]["sl"]


def test_breakeven_before_tp1_after_0_7r(monkeypatch, tg):  # noqa: F811
    ex = _setup(monkeypatch, tg, 101.2)        # 浮盈 0.6 倍：还不动
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(99.0, 1.0), (98.5, 1.0), (98.0, 1.0)]
    ex.price = 101.5                           # 到过 0.75 倍（还没到 TP1 101？这里 TP1 已被越过也没成交——按浮盈算）
    logs = []
    tg.protect_profits(INST, logs.append)
    assert ex.sls() == [(100.1, 3.0)]          # 整笔仓一张止损，在保本价 + 手续费
    assert any("浮盈保本" in m for m in logs)
    ex.price = 100.5                           # 回落：止损不往回挪
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(100.1, 3.0)] and _sl(tg) == 100.1


def test_lock_half_of_the_peak_and_trail_only_up(monkeypatch, tg):  # noqa: F811
    ex = _setup(monkeypatch, tg, 102.4)        # 到过 1.2 倍：锁住最高浮盈 2.4 的一半
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(101.2, 3.0)]
    ex.price = 102.6                           # 锁到 101.3：只紧了 0.1（不到 0.1 倍止损距离 0.2），不改单
    n = len(ex.calls)
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(101.2, 3.0)] and len(ex.calls) == n
    ex.price = 103.0                           # 锁到 101.5：紧了 0.3，改
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(101.5, 3.0)] and _sl(tg) == 101.5
    ex.price = 101.8                           # 回落：最高点记着，不放松
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(101.5, 3.0)]


def test_keeps_trailing_after_tp2_lock(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[dict(POS3, pos="1")], fills=[OPEN_FILL], price=104.0,
                algos=[{"algoId": "s", "posSide": "long", "slTriggerPx": "101", "sz": "1", "state": "live",
                        "tag": "CLI", "cTime": "2000"}])
    _wire(monkeypatch, tg, ex)
    _rec(tg, sl=101.0, stages=[], tp_done=2, breakeven=True, locked=True, risk0=2.0)   # 原来锁利以后就不管了
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(102.0, 1.0)]          # 最后三分之一：到过 2 倍，锁住一半（102），比 TP1 紧


def test_manual_lock_thresholds_follow_leverage(tg):  # noqa: F811
    assert tg._manual_lock_px("long", 100.0, 100.45, None, lever=50) == 100.1        # 50 倍：涨 0.45% 就保本
    assert tg._manual_lock_px("long", 100.0, 100.9, None, lever=50) == 100.45        # 50 倍：涨 0.9% 锁一半
    assert tg._manual_lock_px("long", 100.0, 100.45, None, lever=5) is None          # 5 倍：还是要涨 1%
    assert tg._manual_lock_px("short", 100.0, 99.5, None, lever=50) == 99.9
    assert tg._manual_lock_px("long", 100.0, 101.2, None) == 100.1                    # 不知道杠杆：原来的 1% / 2%
