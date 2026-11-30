"""2026-11-30 r3.11 浮盈保护。用户原话：“现在是否盈利最大化，之前MSTR利润回吐了”“不但要看亏损可控，收益也要可观才行”。
系统单按这笔仓到过的最高浮盈挪止损（只紧不松）：到过止损距离的 1.0 倍 → 保本价加手续费；到过 1.5 倍以上 → 至少锁住最高浮盈的
一半（r3.16 门槛后移 0.7→1.0 / 1.0→1.5）；锁利 / 突破保护以后也照样跟。手动仓的浮盈保护门槛按杠杆算。所有交易所调用都打桩。"""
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


def test_breakeven_before_tp1_after_1r(monkeypatch, tg):  # noqa: F811
    ex = _setup(monkeypatch, tg, 101.8)        # 浮盈 0.9 倍（< 1.0R）：还不动（r3.16：保本门槛 0.7→1.0）
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(99.0, 1.0), (98.5, 1.0), (98.0, 1.0)]
    ex.price = 102.2                           # 到过 1.1 倍（≥ 1.0R 保本、< 1.5R 不锁）
    logs = []
    tg.protect_profits(INST, logs.append)
    assert ex.sls() == [(100.1, 3.0)]          # 整笔仓一张止损，在保本价 + 手续费
    assert any("浮盈保本" in m for m in logs)
    ex.price = 100.5                           # 回落：止损不往回挪
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(100.1, 3.0)] and _sl(tg) == 100.1


def test_lock_half_of_the_peak_and_trail_only_up(monkeypatch, tg):  # noqa: F811
    ex = _setup(monkeypatch, tg, 103.2)        # 到过 1.6 倍（r3.16：锁利门槛 1.0→1.5）：锁住最高浮盈 3.2 的一半
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(101.6, 3.0)]
    ex.price = 103.4                           # 锁到 101.7：只紧了 0.1（不到 0.1 倍止损距离 0.2），不改单
    n = len(ex.calls)
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(101.6, 3.0)] and len(ex.calls) == n
    ex.price = 104.0                           # 锁到 102.0：紧了 0.4，改
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(102.0, 3.0)] and _sl(tg) == 102.0
    ex.price = 102.5                           # 回落：最高点记着，不放松
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(102.0, 3.0)]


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


# ── r3.11 审查修正 / MSTR 复盘补充 ─────────────────────────────────────────────────────────

def test_falls_back_to_breakeven_when_the_lock_is_already_crossed(monkeypatch, tg):  # noqa: F811
    ex = _setup(monkeypatch, tg, 101.6)
    _rec(tg, peak=104.0, risk0=2.0)            # 到过 2 倍（锁一半 = 102），现在回到 101.6：102 挂不上
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(100.1, 3.0)]          # 退一步：保本 + 手续费


def test_never_loosens_a_full_size_tighter_leg(monkeypatch, tg):  # noqa: F811
    legs = [{"algoId": "t", "posSide": "long", "slTriggerPx": "102", "sz": "3", "state": "live", "tag": "CLI",
             "cTime": "2000"},
            {"algoId": "x", "posSide": "long", "slTriggerPx": "99", "sz": "1", "state": "live", "tag": "CLI",
             "cTime": "2000"}]                 # 上一轮撤其余段没撤干净：102 那张已经盖满整笔仓
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL], algos=legs, price=102.6)
    _wire(monkeypatch, tg, ex)
    _rec(tg, sl=101.0, stages=[], breakeven=True, risk0=2.0, peak=103.2)   # 记录里的 sl 还是旧的 101
    tg.protect_profits(INST, lambda m: None)
    assert sorted(ex.sls()) == [(99.0, 1.0), (102.0, 3.0)]                   # 不会挪到更松的 101.6、把 102 撤掉


def test_reattach_keeps_the_trailing_state(monkeypatch, tg):  # noqa: F811
    pos = {"posSide": "long", "pos": "1", "avgPx": "100", "margin": "10", "cTime": "1000"}
    ex = FakeEx(positions=[pos], fills=[OPEN_FILL], price=103.0,
                algos=[{"algoId": "s", "posSide": "long", "slTriggerPx": "101.5", "sz": "1", "state": "live",
                        "tag": "CLI", "cTime": "2000"}])
    _wire(monkeypatch, tg, ex)
    _rec(tg, sl=101.5, stages=[], tp_done=2, breakeven=True, risk0=2.0, peak=103.0, stages_placed=True)
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)            # TP3 那条腿没了：补挂、重写记录
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["risk0"] == 2.0 and rec["peak"] == 103.0


def test_first_sight_backfills_the_peak_since_open(monkeypatch, tg):  # noqa: F811
    # 2026-11-30 MSTR：上线前开的单，13:05 到过高点，现在已经回落——第一次检查就用开仓以来的 5 分钟线补出最高点
    ex = _setup(monkeypatch, tg, 102.0)        # 从补出的高点 103.2 回落到 102.0（锁利价 101.6 仍在现价之下，挂得上）
    base = ex.okx_json

    def oj(*a, timeout=60):
        if a[:2] == ("market", "candles") and "5m" in a:
            return [["2000", "100", "103.5", "100", "103.2", "1"], ["900", "99", "99", "99", "99", "1"]]   # 开仓前那根不算
        return base(*a, timeout=timeout)

    monkeypatch.setattr(tg, "_okx_json", oj)
    tg.protect_profits(INST, lambda m: None)
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["peak"] == 103.2 and rec["ctime"] == 1000.0                  # 到过 1.6 倍（r3.16 锁利 1.5：锁一半 101.6，用收盘价不取插针高 103.5）
    assert ex.sls() == [(101.6, 3.0)]


def test_short_side_trails_down(monkeypatch, tg):  # noqa: F811
    pos = {"posSide": "short", "pos": "3", "avgPx": "100", "margin": "10", "cTime": "1000"}
    legs = [{"algoId": a, "posSide": "short", "slTriggerPx": px, "sz": "1", "state": "live", "tag": "CLI",
             "cTime": "2000"} for a, px in (("s1", "101.0"), ("s2", "101.5"), ("s3", "102.0"))]
    ex = FakeEx(positions=[pos], fills=[{"posSide": "short", "side": "sell", "tag": "CLI", "ts": "1000",
                                         "fillPx": "100"}], algos=legs, price=96.8)
    _wire(monkeypatch, tg, ex)
    tg.save_state({"positions": {f"{INST}|short": {"instId": INST, "posSide": "short", "sz": 3, "entry": 100.0,
                                                   "sl": 102.0, "tp1": 99.0, "tp2": 98.0, "tp3": 97.0,
                                                   "stages": [101.0, 101.5], "stages_placed": True}}})
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls("short") == [(98.4, 3.0)]   # 到过 1.6 倍（r3.16 锁利 1.5）：锁住 3.2 的一半，止损 98.4
