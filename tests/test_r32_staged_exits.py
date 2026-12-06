"""2026-11-30 r3.2：分段止损（三段碰价就平）、分段止盈（三段）在桥接和防护里的落地。
用户原话：“保留三段碰价就平，但是这三段应该是根据实际情况动态的”“止盈也是分段的吧，保证盈利最大化和安全性”。
所有 OKX 调用都打桩。"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import pytest

import pa_agent_bridge_live_soxl as bridge

ROOT = Path(__file__).resolve().parents[1]
INST = "SOL-USDT-SWAP"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


# ── 桥接：分段的张数和命令 ─────────────────────────────────────────────────────────

def test_sl_legs_and_split_tps():
    assert bridge.sl_legs(98.0, [99.0, 98.5], 3, 1) == [(99.0, 1), (98.5, 1), (98.0, 1)]
    assert bridge.sl_legs(98.0, [99.0, 98.5], 10, 1) == [(99.0, 3), (98.5, 3), (98.0, 4)]   # 结构止损拿余数
    assert bridge.sl_legs(98.0, [99.0, 98.5], 2, 1) == [(99.0, 1), (98.0, 1)]   # 分不出三段：留离入场价近的那段
    assert bridge.sl_legs(98.0, [99.0, 98.5], 1, 1) == [(98.0, 1)]
    assert bridge.sl_legs(98.0, [], 5, 1) == [(98.0, 5)]                          # 没有分段：原来的一张止损
    assert bridge.split_tps(10, [101, 102, 103], 1) == [(101, 3), (102, 3), (103, 4)]
    assert bridge.split_tps(2, [101, 102, 103], 1) == [(101, 1), (102, 1)]        # 分不出三段：只留近的
    assert bridge.split_tps(10, [101, None, None], 1) == [(101, 10)]
    assert bridge.split_tp(10, 101, 102, 1) == [(101, 5), (102, 5)]               # 旧接口不变
    assert bridge.split_tp(10, 101, None, 1) == [(101, 10)]
    assert bridge.stage_sizes(0.3, 3, 0.1) == [0.1, 0.1, 0.1]


class FakeEx:
    """交易所打桩：算法单、挂单、持仓、成交、现价都在内存里，下单 / 改单 / 撤单会改它们。"""

    def __init__(self, positions=(), algos=(), orders=(), fills=(), price=100.0):
        self.positions, self.algos, self.orders = list(positions), [dict(a) for a in algos], list(orders)
        self.fills, self.price = list(fills), price
        self.calls, self.placed, self.tps = [], [], []

    def okx_json(self, *args, timeout=60):
        if args[:3] == ("swap", "algo", "place") and "--clOrdId" in args:
            if self.run_cmd(list(args)):
                a = self.algos[-1]
                return [{"algoId":a["algoId"], "algoClOrdId":a["algoClOrdId"], "sCode":"0"}]
            return None
        if args[:2] == ("account", "positions"):
            return [dict(p) for p in self.positions]
        if args[:2] == ("swap", "orders"):
            return list(self.orders)
        if args[:3] == ("swap", "algo", "orders"):
            return [dict(a) for a in self.algos]
        if args[:2] == ("market", "ticker"):
            return [{"last": str(self.price)}]
        if args[:2] == ("swap", "fills"):
            return list(self.fills)
        return None

    def okx(self, *args, timeout=60):
        self.calls.append(args)
        a = list(args)
        if a[:3] == ["swap", "algo", "amend"]:
            aid = a[a.index("--algoId") + 1]
            for x in self.algos:
                if x["algoId"] == aid:
                    if "--newSz" in a:
                        x["sz"] = a[a.index("--newSz") + 1]
                    if "--newSlTriggerPx" in a:
                        x["slTriggerPx"] = a[a.index("--newSlTriggerPx") + 1]
        if a[:3] == ["swap", "algo", "cancel"]:
            aid = a[a.index("--algoId") + 1]
            self.algos = [x for x in self.algos if x["algoId"] != aid]
        return True, ""

    def run_cmd(self, cmd):
        self.placed.append(cmd)
        if "algo" in cmd and "--slTriggerPx" in cmd:
            d = dict(zip(cmd, cmd[1:]))
            self.algos.append({"instId":d.get("--instId"), "side":d.get("--side"),
                               "algoClOrdId":d.get("--clOrdId"), "slOrdPx":"-1",
                               "slTriggerPxType":"last", "tdMode":d.get("--tdMode"), "ordType":"conditional", "algoId": f"n{len(self.placed)}", "posSide": d["--posSide"], "sz": d["--sz"],
                               "slTriggerPx": d["--slTriggerPx"], "state": "live", "tag": "CLI", "cTime": "5000"})
        return True

    def sls(self, side="long"):
        return sorted(((float(a["slTriggerPx"]), float(a["sz"])) for a in self.algos
                       if a.get("posSide") == side and a.get("slTriggerPx")), reverse=(side == "long"))


@pytest.fixture
def tg(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("trade_guard_r32", ROOT / "trade_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "trade_state.json")
    monkeypatch.setattr(mod, "BASE", tmp_path)
    return mod


def _wire(monkeypatch, tg, ex):
    monkeypatch.setattr(tg, "_okx_json", ex.okx_json)
    monkeypatch.setattr(tg, "_okx", ex.okx)
    monkeypatch.setattr(bridge, "okx_json", ex.okx_json)
    monkeypatch.setattr(bridge, "run_cmd", ex.run_cmd)
    monkeypatch.setattr(bridge, "place_tp_legs",
                        lambda inst, side, levels, tick_sz=0.0: (ex.tps.append(levels) or (True, "限价")))


OPEN_FILL = {"posSide": "long", "side": "buy", "tag": "CLI", "ts": "1000", "fillPx": "100"}
POS3 = {"posSide": "long", "pos": "3", "avgPx": "100", "margin": "10", "cTime": "1000"}


def _plan_state(tg, **extra):
    plan = {"instId": INST, "posSide": "long", "entry": 100.0, "sl": 98.0, "tp1": 101.0, "tp2": 102.0,
            "tp3": 103.0, "stages": [99.0, 98.5], "placed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    plan.update(extra)
    tg.save_state({"plans": {f"{INST}|long|100.0": plan}})


def test_place_protection_places_three_stops_and_three_take_profits(monkeypatch):
    ex = FakeEx()
    monkeypatch.setattr(bridge, "run_cmd", ex.run_cmd)
    monkeypatch.setattr(bridge, "query_rows", lambda *a: [dict(x) for x in ex.algos])
    monkeypatch.setattr(bridge, "place_tp_legs",
                        lambda inst, side, levels, tick_sz=0.0: (ex.tps.append(levels) or (True, "限价")))
    ok, how = bridge.place_protection(INST, "long", 9.0, 98.0, 101.0, 102.0, 1.0, execute=True,
                                      tick_sz=0.01, tp3=103.0, stages=[99.0, 98.5])
    assert ok and "3 段" in how
    assert ex.sls() == [(99.0, 3.0), (98.5, 3.0), (98.0, 3.0)]
    assert ex.tps == [[(101.0, 3.0), (102.0, 3.0), (103.0, 3.0)]]


def test_build_commands_carries_stages_and_tp3():
    dec = {"order_type": "突破单", "order_direction": "做多", "entry_price": 100.0, "stop_loss_price": 98.0,
           "take_profit_price": 101.0, "take_profit_price_2": 102.0, "take_profit_price_3": 103.0,
           "stop_stages": [99.0, 100.5, 98.5], "trade_confidence": 60}
    _, d = bridge.build_commands(dec, INST, 50, 25, 1.0, 1.0, 0.01)
    assert d["stop_stages"] == [99.0, 98.5] and d["take_profit_price_3"] == 103.0   # 不在入场价和止损之间的去掉
    _, d = bridge.build_commands(dec, INST, 50, 25, 1.0, 1.0, 0.01, force_market=True, live_px=100.2,
                                 recompute_protection=True)
    assert d["stop_stages"] == [] and d["take_profit_price_3"] is None              # 对冲按成交价重算：不分段


# ── 防护：成交后补段、张数跟随、止盈后移止损、时间止损 ─────────────────────────────────

def test_trigger_fill_gets_stages_and_three_take_profits(monkeypatch, tg):
    # 触发单成交：交易所只挂了附带的结构止损（全仓 3 张），没有止盈
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL], price=100.2,
                algos=[{"algoId": "att", "posSide": "long", "slTriggerPx": "98.0", "sz": "3", "state": "live",
                        "tag": "", "cTime": "900"}])
    _wire(monkeypatch, tg, ex)
    _plan_state(tg)
    logs = []
    assert tg.attach_missing_oco(INST, 1.0, logs.append, None, 0.01) == ["long"]
    assert ex.sls() == [(99.0, 1.0), (98.5, 1.0), (98.0, 1.0)]                      # 三段各三分之一
    assert ex.tps == [[(101.0, 1.0), (102.0, 1.0), (103.0, 1.0)]]
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["stages"] == [99.0, 98.5] and rec["stages_placed"] and rec["tp3"] == 103.0 and rec["sz"] == 3
    # 下一轮：都在了，不再动
    n = len(ex.placed)
    ex.orders = [{"ordId": "t1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "101",
                  "sz": "1", "state": "live"}]
    assert tg.attach_missing_oco(INST, 1.0, logs.append, None, 0.01) == [] and len(ex.placed) == n


def test_stage_already_passed_is_not_placed(monkeypatch, tg):
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL], price=98.8,                    # 现价已经跌过 99.0
                algos=[{"algoId": "att", "posSide": "long", "slTriggerPx": "98.0", "sz": "3", "state": "live",
                        "tag": "", "cTime": "900"}])
    _wire(monkeypatch, tg, ex)
    _plan_state(tg)
    logs = []
    tg.attach_missing_oco(INST, 1.0, logs.append, None, 0.01)
    assert ex.sls() == [(98.5, 1.0), (98.0, 2.0)] and any("已越过分段止损 [99.0]" in m for m in logs)


def test_reconcile_spreads_the_position_over_the_stop_legs(monkeypatch, tg):
    legs = [{"algoId": a, "posSide": "long", "slTriggerPx": px, "sz": "3", "state": "live", "tag": "CLI",
             "cTime": "2000"} for a, px in (("s1", "99.0"), ("s2", "98.5"), ("s3", "98.0"))]
    ex = FakeEx(positions=[POS3], fills=[OPEN_FILL], algos=legs)
    _wire(monkeypatch, tg, ex)
    tg.reconcile_algos(INST, lambda m: None, 1.0)
    assert ex.sls() == [(99.0, 1.0), (98.5, 1.0), (98.0, 1.0)]
    ex.positions = [dict(POS3, pos="2")]                                            # 只剩 2 张：分不出三段
    tg.reconcile_algos(INST, lambda m: None, 1.0)
    assert ex.sls() == [(99.0, 1.0), (98.0, 1.0)]                                   # 撤掉中间那段，留近的和结构止损


def _rec(tg, **extra):
    rec = {"instId": INST, "posSide": "long", "sz": 3, "entry": 100.0, "sl": 98.0, "tp1": 101.0, "tp2": 102.0,
           "tp3": 103.0, "stages": [99.0, 98.5], "stages_placed": True}
    rec.update(extra)
    tg.save_state({"positions": {f"{INST}|long": rec}})


def test_tp1_fill_moves_stops_to_breakeven_and_tp2_locks_tp1(monkeypatch, tg):
    legs = [{"algoId": a, "posSide": "long", "slTriggerPx": px, "sz": "1", "state": "live", "tag": "CLI",
             "cTime": "2000"} for a, px in (("s1", "99.0"), ("s2", "98.5"), ("s3", "98.0"))]
    tp1 = {"posSide": "long", "side": "sell", "tag": "CLI", "ts": "3000", "fillPx": "101"}
    ex = FakeEx(positions=[dict(POS3, pos="2")], fills=[OPEN_FILL, tp1], algos=legs, price=101.2)
    _wire(monkeypatch, tg, ex)
    _rec(tg)
    logs = []
    tg.protect_profits(INST, logs.append)
    assert ex.sls() == [(100.1, 2.0)]                                                # 只留一张，在保本价（r3.11 加手续费），管剩下的 2 张
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["breakeven"] and rec["tp_done"] == 1 and rec["sl"] == 100.1 and rec["stages"] == []
    # TP2 也成交了：止损移到 TP1
    ex.positions = [dict(POS3, pos="1")]
    ex.fills.append({"posSide": "long", "side": "sell", "tag": "CLI", "ts": "4000", "fillPx": "102"})
    ex.price = 101.9   # r3.11：最高浮盈 0.95 倍，还没到“锁一半”那档（那档见 test_r311_profit_protect）
    tg._FILLS_CACHE.clear()
    tg.protect_profits(INST, logs.append)
    assert ex.sls() == [(101.0, 1.0)]
    rec = tg.load_state()["positions"][f"{INST}|long"]
    assert rec["locked"] and rec["tp_done"] == 2 and rec["sl"] == 101.0


def test_stop_stage_fill_is_not_mistaken_for_tp1(monkeypatch, tg):
    # 第一段止损成交（卖在 99.0），仓位也少了三分之一，但不是止盈：止损不动
    legs = [{"algoId": a, "posSide": "long", "slTriggerPx": px, "sz": "1", "state": "live", "tag": "CLI",
             "cTime": "2000"} for a, px in (("s2", "98.5"), ("s3", "98.0"))]
    stop1 = {"posSide": "long", "side": "sell", "tag": "", "ts": "3000", "fillPx": "99.0"}
    ex = FakeEx(positions=[dict(POS3, pos="2")], fills=[OPEN_FILL, stop1], algos=legs, price=100.6)
    _wire(monkeypatch, tg, ex)
    _rec(tg)
    tg.protect_profits(INST, lambda m: None)
    assert ex.sls() == [(98.5, 1.0), (98.0, 1.0)] and not [c for c in ex.calls if c[:3] == ("swap", "algo", "amend")]
    assert not tg.load_state()["positions"][f"{INST}|long"].get("breakeven")


def test_time_stop_still_applies_after_a_stop_stage(monkeypatch, tg):
    old = str((time.time() - 9 * 3600) * 1000)
    ex = FakeEx(positions=[dict(POS3, pos="2", cTime=old)],
                fills=[dict(OPEN_FILL, ts=old)])
    _wire(monkeypatch, tg, ex)
    closed = []
    monkeypatch.setattr(tg, "close_position_market", lambda inst, side, log: closed.append(side) or True)
    _rec(tg)                                                    # 被止损段平掉 1 张、没碰过 TP1：照样时间止损
    tg.close_stale_positions(INST, lambda m: None)
    assert closed == ["long"]
    closed.clear()
    _rec(tg, breakeven=True, tp_done=1)                         # TP1 成交过、已保本：不管
    tg.close_stale_positions(INST, lambda m: None)
    assert closed == []
