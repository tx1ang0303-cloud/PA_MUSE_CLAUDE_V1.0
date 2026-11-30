"""2026-12-01 r3.18（用户“放开跑”）：强趋势顺势单（§2.4 强 AIL + 放量、非试仓）末段 1/3 放开 2R 封顶——
brooks_rules 给它 runner=True / tp3=None，protect_profits 在 TP2 成交后按峰值回撤 RUNNER_TRAIL_ATR 个 ATR 跟踪止盈。
所有交易所调用都打桩。"""
from __future__ import annotations

from test_r32_staged_exits import INST, OPEN_FILL, POS3, FakeEx, _wire, tg  # noqa: F401  （tg 是 fixture）


def _runner_rec(tg):  # noqa: F811
    tg.save_state({"positions": {f"{INST}|long": {
        "instId": INST, "posSide": "long", "sz": 3, "entry": 100.0, "sl": 101.0,
        "tp1": 101.0, "tp2": 102.0, "tp3": None,                       # 末段无固定 TP3
        "stages": [], "stages_placed": True, "tp_done": 2, "breakeven": True, "locked": True,
        "risk0": 2.0, "runner": True, "runner_atr": 2.0}}})


def _tp_fills():
    return [OPEN_FILL,
            {"posSide": "long", "side": "sell", "tag": "CLI", "ts": "3000", "fillPx": "101"},   # TP1 成交
            {"posSide": "long", "side": "sell", "tag": "CLI", "ts": "4000", "fillPx": "102"}]    # TP2 成交 → done=2


def test_runner_trails_the_last_third_by_atr_once_tp2_done(monkeypatch, tg):  # noqa: F811
    legs = [{"algoId": "s", "posSide": "long", "slTriggerPx": "101", "sz": "1", "state": "live",
             "tag": "CLI", "cTime": "2000"}]
    ex = FakeEx(positions=[dict(POS3, pos="1")], fills=_tp_fills(), algos=legs, price=110.0)
    _wire(monkeypatch, tg, ex)
    _runner_rec(tg)
    tg.protect_profits(INST, lambda m: None)
    # 峰值 110、回撤 1.5×ATR(2.0)=3 → 止损 107；比锁利(101)、浮盈锁半(105)都紧，“只紧不松”取 107
    assert ex.sls() == [(107.0, 1.0)]
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["sl"] == 107.0


def test_runner_trail_only_tightens_never_loosens(monkeypatch, tg):  # noqa: F811
    legs = [{"algoId": "s", "posSide": "long", "slTriggerPx": "107", "sz": "1", "state": "live",
             "tag": "CLI", "cTime": "2000"}]
    ex = FakeEx(positions=[dict(POS3, pos="1")], fills=_tp_fills(), algos=legs, price=108.0)   # 从 110 回落到 108
    _wire(monkeypatch, tg, ex)
    tg.save_state({"positions": {f"{INST}|long": {
        "instId": INST, "posSide": "long", "sz": 3, "entry": 100.0, "sl": 107.0,
        "tp1": 101.0, "tp2": 102.0, "tp3": None, "stages": [], "stages_placed": True, "tp_done": 2,
        "breakeven": True, "locked": True, "risk0": 2.0, "runner": True, "runner_atr": 2.0,
        "peak": 110.0}}})                                             # 最高点记着 110
    n = len(ex.calls)
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(107.0, 1.0)] and len(ex.calls) == n          # 回撤不放松止损，也不改单
