"""2026-11-30 r3.6：区间转趋势——拿着区间仓、出现顺着仓位方向的强推（K 线 + 成交量）时，TP3 挪到边缘外一个区间高度，
最后三分之一跟着走；真突破后止损挪到突破点往回 10% 区间高度。
用户原话：“所以走区间的票有可能变成趋势”“其实还是要看k线和成交量”“3.6做好后审查发布”。所有 OKX 调用都打桩。"""
from __future__ import annotations

from types import SimpleNamespace as B

import auto_trade_cycle as cycle
import brooks_rules as br
from test_r32_history_closed import rsb  # noqa: F401  （rsb 是 fixture：日志写到临时目录）
from test_r32_staged_exits import FakeEx, _wire, tg  # noqa: F401  （tg 是 fixture）

INST = "SOXL-USDT-SWAP"


def _bars(o, h, l, c, v):
    return [B(open=o, high=h, low=l, close=c, volume=v)] + [B(open=1, high=1, low=1, close=1, volume=1.0)] * 20


def test_bar_push_needs_a_strong_bar_and_volume():
    assert br.bar_push(_bars(100, 101.05, 99.95, 101.0, 2.5)) == "bullish"           # 大阳线、收在顶部、放量 2.5 倍
    assert br.bar_push(_bars(101, 101.05, 99.95, 100.0, 2.5)) == "bearish"
    assert br.bar_push(_bars(100, 101.05, 99.95, 101.0, 1.5)) is None                # 量不够
    assert br.bar_push(_bars(100, 102.0, 99.0, 100.9, 3.0)) is None                  # 实体太小（上影线长）


def test_cycle_hands_the_last_third_to_the_trend_once(monkeypatch, rsb):  # noqa: F811
    calls = []
    monkeypatch.setattr(cycle.trade_guard, "extend_runner",
                        lambda inst, side, tp3, edge, stop, log: calls.append((inst, side, tp3, edge, stop)) or True)
    st = {"filled": {"long": {"entry": 38.05}}, "range": {"high": 38.46, "low": 37.98, "height": 0.48}}
    cycle._maybe_release_runner(INST, st, {"push": "bearish", "k1_close": 38.4})     # 逆着仓位：不动
    assert not calls
    cycle._maybe_release_runner(INST, st, {"push": "bullish", "k1_close": 38.1})      # 下沿的放量反弹：不放开
    assert not calls
    cycle._maybe_release_runner(INST, st, {"push": "bullish", "k1_close": 38.4})      # 推到上沿附近
    assert calls == [(INST, "long", 38.94, 38.46, 38.41)] and st["filled"]["long"]["runner"]
    cycle._maybe_release_runner(INST, st, {"push": "bullish", "k1_close": 38.45})     # 每笔仓只做一次
    assert len(calls) == 1


class AmendEx(FakeEx):
    def okx(self, *args, timeout=60):
        a = list(args)
        if a[:2] == ["swap", "amend"]:
            self.calls.append(args)
            oid = a[a.index("--ordId") + 1]
            for o in self.orders:
                if o["ordId"] == oid:
                    o["px"] = a[a.index("--newPx") + 1]
            return True, ""
        return super().okx(*args, timeout=timeout)


def test_guard_moves_tp3_and_trails_after_the_breakout(monkeypatch, tg):  # noqa: F811
    pos = {"posSide": "long", "pos": "1", "avgPx": "38.05", "margin": "10", "cTime": "1000"}
    tps = [{"ordId": f"t{i}", "ordType": "post_only", "side": "sell", "posSide": "long", "px": px, "sz": "1",
            "state": "live", "tag": "CLI"} for i, px in ((3, "38.39"),)]
    ex = AmendEx(positions=[pos], orders=tps, price=38.47,
                 fills=[{"posSide": "long", "side": "buy", "tag": "CLI", "ts": "1000", "fillPx": "38.05"},
                        {"posSide": "long", "side": "sell", "ts": "2000", "fillPx": "38.22"},
                        {"posSide": "long", "side": "sell", "ts": "3000", "fillPx": "38.31"}],
                 algos=[{"algoId": "s", "posSide": "long", "slTriggerPx": "38.22", "sz": "1", "state": "live",
                         "tag": "CLI"}])
    monkeypatch.setattr(tg, "_okx", ex.okx)
    _wire(monkeypatch, tg, ex)
    monkeypatch.setattr(tg, "_okx", ex.okx)
    tg.save_state({"positions": {f"{INST}|long": {"instId": INST, "posSide": "long", "entry": 38.05, "ctime": 1000,
                                                  "sz": 3, "sl": 38.22, "tp1": 38.22, "tp2": 38.31, "tp3": 38.39,
                                                  "tp_done": 2, "breakeven": True, "locked": True}}})
    assert tg.extend_runner(INST, "long", 38.94, 38.46, 38.41, lambda m: None)
    assert ex.orders[0]["px"] == "38.94"                                               # TP3 挪到等距目标
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["runner"] and rec["tp3"] == 38.94
    tg.protect_profits(INST, lambda m: None, 0.01)                                    # 现价 38.47 已越过上沿 38.46
    assert ex.sls() == [(38.41, 1.0)] and tg.load_state()["positions"][f"{INST}|long"]["runner_stopped"]


# ── r3.6 审查修正：手动仓的系统止损 ────────────────────────────────────────────────────────

MPOS = {"posSide": "long", "pos": "3", "avgPx": "100", "margin": "10", "cTime": "1000", "liqPx": "90", "mgnMode": "isolated"}
MFILL = {"posSide": "long", "side": "buy", "tag": "", "ts": "1000", "fillPx": "100"}


def test_backstop_is_kept_when_it_cannot_be_recomputed_and_never_loosened(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[MPOS], fills=[MFILL], price=100.5)
    _wire(monkeypatch, tg, ex)
    run = lambda: tg.protect_manual_positions(INST, lambda m: None, 0.01)  # noqa: E731
    run()
    assert ex.sls() == [(92.5, 3.0)]
    ex.positions = [dict(MPOS, liqPx="")]                                            # 强平价拿不到：留着原来那张
    run()
    assert ex.sls() == [(92.5, 3.0)]
    ex.positions = [MPOS]
    ex.price = 92.0                                                                  # 现价穿过兜底（插针）：不往强平价放松
    run()
    assert ex.sls() == [(92.5, 3.0)]


def test_partial_user_stop_keeps_the_system_backstop(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[MPOS], fills=[MFILL], price=100.5,
                algos=[{"instId": INST, "side":"sell", "ordType":"conditional", "slOrdPx":"-1", "slTriggerPxType":"last", "tdMode":"isolated", "algoId": "u", "posSide": "long", "slTriggerPx": "95", "sz": "1", "state": "live", "tag": ""}])
    _wire(monkeypatch, tg, ex)
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    assert sorted(ex.sls()) == [(92.5, 3.0), (95.0, 1.0)]                           # 用户只盖了 1 张：系统兜底照挂整笔
    assert "--cxlOnClosePos" in ex.placed[0]                                         # 仓位平掉时交易所自动撤


def test_attach_rewrite_keeps_runner_fields(monkeypatch, tg):  # noqa: F811
    pos = {"posSide": "long", "pos": "1", "avgPx": "38.05", "margin": "10", "cTime": "1000"}
    ex = FakeEx(positions=[pos], fills=[{"posSide": "long", "side": "buy", "tag": "CLI", "ts": "1000", "fillPx": "38.05"}],
                algos=[{"algoId": "s", "posSide": "long", "slTriggerPx": "38.41", "sz": "1", "state": "live", "tag": "CLI"}],
                price=38.6)
    _wire(monkeypatch, tg, ex)
    tg.save_state({"positions": {f"{INST}|long": {"instId": INST, "posSide": "long", "entry": 38.05, "ctime": 1000, "sz": 3,
                                                  "sl": 38.41, "tp1": 38.22, "tp2": 38.31, "tp3": 38.94, "tp_done": 2,
                                                  "breakeven": True, "runner": True, "runner_edge": 38.46,
                                                  "runner_stop": 38.41, "runner_stopped": True, "stages_placed": True}}})
    tg.attach_missing_oco(INST, 1.0, lambda m: None, None, 0.01)                     # TP3 那条腿没了：补挂、重写记录
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["runner"] and rec["runner_stopped"] and rec["runner_stop"] == 38.41
    assert ex.tps == [[(38.94, 1.0)]]                                                # 只补 TP3（等距目标）
