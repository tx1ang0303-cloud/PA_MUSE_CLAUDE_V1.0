"""r3.26 执行层修复（GPT 执行审查 5 项）：①杠杆命令硬失败也停不下主单、②撤单补"待终态确认"再释放预留、
③回踩单先确认突破再等回踩入场、④runner 单给末段留尾仓。所有 OKX 调用都打桩，绝不触碰真实交易所。
（⑤ r3.25 额度抢占门槛修正见 test_r325_quota_preempt.py）"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge


@pytest.fixture
def rsb(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_RANGE_MODE", "fixed60")   # 本组回归验证既有固定窗口订单与对账路径
    for name, val in (("BASE", tmp_path), ("LOG", tmp_path / "auto_trade.log"),
                      ("TRADE_JOURNAL", tmp_path / "trade_journal.jsonl"),
                      ("RULES_PENDING_FILE", tmp_path / "rules_pending.json"),
                      ("RANGE_STATE_FILE", tmp_path / "range_state.json"),
                      ("RULES_SHADOW_LOG", tmp_path / "rules_shadow.jsonl")):
        monkeypatch.setattr(cycle, name, val, raising=False)
    return tmp_path


# ============ ① 杠杆命令硬失败也停、不下主单 ============

def test_leverage_command_failure_blocks_main_order(monkeypatch, tmp_path):
    """市价/轮询路径：设杠杆命令本身失败（run_cmd 返回 False）时，绝不能继续下主单。
    回归 GPT #1：原判据 `ok_run and not leverage_ok` 在命令硬失败时短路跳过、循环继续下了主单。"""
    dec_file = tmp_path / "d.json"
    dec_file.write_text(json.dumps({"symbol": "SOL", "stage2_decision": {
        "order_direction": "做多", "order_type": "突破单", "trade_confidence": 60,
        "entry_price": 100.0, "stop_loss_price": 99.0, "take_profit_price": 101.0}}), encoding="utf-8")
    detail = {"sz": 1.0, "posSide": "long", "lever": 5, "entry_price": 100.0,
              "stop_loss_price": 99.0, "take_profit_price": 101.0}
    monkeypatch.setattr(bridge, "check_decision", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(bridge, "live_price", lambda inst: 100.0)
    monkeypatch.setattr(bridge, "build_commands",
                        lambda *a, **k: ([["okx", "set-leverage"], ["okx", "order"]], detail))
    monkeypatch.setattr(bridge, "plan_still_valid", lambda *a, **k: (True, ""))
    monkeypatch.setattr(bridge, "leverage_ok", lambda *a, **k: True)   # 即便回读 OK，命令失败也必须停
    monkeypatch.setattr(bridge, "record_plan", lambda *a, **k: None)
    monkeypatch.setattr(bridge, "place_protection", lambda *a, **k: pytest.fail("不该挂保护单"))
    monkeypatch.setattr(bridge, "position_exists", lambda *a, **k: pytest.fail("不该查/下主单"))
    calls = []

    def fake_run_cmd(cmd):
        calls.append(cmd)
        return False if len(calls) == 1 else True   # 第一条（设杠杆）失败
    monkeypatch.setattr(bridge, "run_cmd", fake_run_cmd)
    monkeypatch.setattr("sys.argv", ["bridge", "--decision", str(dec_file), "--inst-id", "SOL-USDT-SWAP",
                                     "--symbol", "SOL", "--execute", "--confirm-live", "--force-market"])
    rc = bridge.main()
    assert rc == 0
    assert calls == [["okx", "set-leverage"]]   # 只跑了设杠杆这一条，主单 ["okx","order"] 从没被执行


# ============ ② 撤单"受理成功"≠终态：订单仍 live 时不释放预留 ============

def _range_st(order):
    return {"symbol": "ZEC", "inst": "ZEC-USDT-SWAP", "orders": {"long": [order]}, "filled": {}}


def _order(oid="O1", margin=100.0):
    return {"ord_id": oid, "tier": "inner", "px": 1.0, "sl": 0.9, "tp1": 1.1, "margin": margin, "placed": 1000.0}


def test_drop_keeps_order_while_still_live(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: True)   # 撤单受理成功
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)               # 累计成交 0
    monkeypatch.setattr(cycle, "_order_state", lambda inst, oid: "live")           # 但订单仍 live（未终态）
    st = _range_st(_order())
    dropped = cycle._drop_range_order("ZEC-USDT-SWAP", st, "long", st["orders"]["long"][0], "测试", 2000.0)
    assert dropped is False                       # 没从记录拿掉
    assert st["orders"]["long"]                    # 预留仍在（margin 仍被 _range_reserved_margin 算）
    assert st["orders"]["long"][0].get("canceling")


def test_drop_removes_when_terminal(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: True)
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)
    monkeypatch.setattr(cycle, "_order_state", lambda inst, oid: "canceled")       # 终态
    st = _range_st(_order())
    dropped = cycle._drop_range_order("ZEC-USDT-SWAP", st, "long", st["orders"]["long"][0], "测试", 2000.0)
    assert dropped is True
    assert not st["orders"].get("long")            # 已移除，释放预留


def test_drop_keeps_order_when_state_unknown(monkeypatch, rsb):
    # r3.26.1（GPT 复核 #2）：状态查询失败（None）时，不能当"已撤、没成交"释放预留——保守保留，下一轮再确认。
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: True)
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)
    monkeypatch.setattr(cycle, "_order_state", lambda inst, oid: None)             # 状态未知（第二次查询失败）
    st = _range_st(_order())
    dropped = cycle._drop_range_order("ZEC-USDT-SWAP", st, "long", st["orders"]["long"][0], "测试", 2000.0)
    assert dropped is False
    assert st["orders"]["long"] and st["orders"]["long"][0].get("canceling")   # 预留仍在


# ============ ③ 回踩单先确认突破、再等回踩才入场 ============

def _pb_trade(pullback=True, entry=70.3, brk=70.5):
    plan = {"order_direction": "做多", "entry_price": entry, "stop_loss_price": 70.0,
            "take_profit_price": 71.0, "take_profit_price_2": 71.4, "estimated_win_rate": 60,
            "trade_confidence": 60, "tier": "确认", "pullback": pullback, "breakout_px": brk,
            "cost_win_pct": 0.0008, "cost_loss_pct": 0.0012}
    return {"symbol": "SOL", "outcome": "trade", "setup": "H2", "system": "crypto", "plan": plan}


@pytest.fixture
def pb_setup(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: (None, 0.0))   # poll 模式
    executed = []
    monkeypatch.setattr(cycle, "execute_rule_setup", lambda sym, st: executed.append(st["inst"]))
    return executed


def _live(monkeypatch, px):
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: px)


def test_pullback_no_breakout_does_not_enter(monkeypatch, pb_setup):
    cycle.register_rule_setups([_pb_trade()], now=1000.0)
    _live(monkeypatch, 70.4)   # 到了回踩价 70.3 之上、但从没突破 70.5
    cycle.process_rule_triggers(now=1100.0)
    assert pb_setup == []                               # 没突破就不入场（原 bug 会在这里追进去）
    assert cycle._load_pending()["SOL-USDT-SWAP"].get("broke") is not True


def test_pullback_breakout_then_runaway_does_not_enter(monkeypatch, pb_setup):
    cycle.register_rule_setups([_pb_trade()], now=1000.0)
    _live(monkeypatch, 70.6)   # 先突破
    cycle.process_rule_triggers(now=1100.0)
    assert pb_setup == [] and cycle._load_pending()["SOL-USDT-SWAP"]["broke"] is True
    _live(monkeypatch, 70.8)   # 一路拉走、没回踩到 70.3
    cycle.process_rule_triggers(now=1200.0)
    assert pb_setup == []                               # 没回踩就不成交


def test_pullback_breakout_then_pullback_enters(monkeypatch, pb_setup):
    cycle.register_rule_setups([_pb_trade()], now=1000.0)
    _live(monkeypatch, 70.6)   # 先突破
    cycle.process_rule_triggers(now=1100.0)
    _live(monkeypatch, 70.25)  # 回踩到入场价 70.3 以内（仍在止损 70.0 之上）
    cycle.process_rule_triggers(now=1200.0)
    assert pb_setup == ["SOL-USDT-SWAP"]                # 突破后回踩才入场


def test_non_pullback_single_enters_on_breakout(monkeypatch, pb_setup):
    cycle.register_rule_setups([_pb_trade(pullback=False, entry=70.5)], now=1000.0)
    _live(monkeypatch, 70.5)   # 非回踩单 entry=突破点，刚触及即按突破方向触发（现价重算 RR=1.0 过线）
    cycle.process_rule_triggers(now=1100.0)
    assert pb_setup == ["SOL-USDT-SWAP"]


def test_pullback_single_never_places_exchange_trigger(monkeypatch, rsb):
    # r3.26.1（GPT 复核 #3）：即便交易所条件单开着且能挂上，回踩单也不挂交易所条件单（只走每轮检查），
    # 否则交易所会在回踩价直接触发、绕过突破确认。非回踩单照旧挂交易所条件单。
    monkeypatch.setattr(cycle, "RULES_USE_TRIGGER_ORDERS", True, raising=False)
    placed = []
    monkeypatch.setattr(cycle, "place_rule_trigger",
                        lambda sym, st, reserved=0.0: placed.append(st.get("symbol")) or ("A1", 50.0))
    pb = cycle.register_rule_setups([_pb_trade(pullback=True)], now=1000.0)["SOL-USDT-SWAP"]
    assert placed == [] and pb["mode"] == "poll" and "algo_id" not in pb   # 回踩单不挂交易所条件单
    np = cycle.register_rule_setups([_pb_trade(pullback=False, entry=70.5)], now=2000.0)["SOL-USDT-SWAP"]
    assert placed == ["SOL"] and np["mode"] == "trigger"                   # 非回踩单照旧挂


# ============ ④ runner 单给末段留尾仓（止损仍覆盖全仓） ============

class _Ex:
    def __init__(self):
        self.algos, self.placed, self.tps = [], [], []

    def run_cmd(self, cmd):
        self.placed.append(cmd)
        if "algo" in cmd and "--slTriggerPx" in cmd:
            d = dict(zip(cmd, cmd[1:]))
            self.algos.append({"posSide": d["--posSide"], "sz": d["--sz"], "slTriggerPx": d["--slTriggerPx"],
                               "state": "live"})
        return True

    def sl_sum(self):
        return round(sum(float(a["sz"]) for a in self.algos if a.get("slTriggerPx")), 8)

    def tp_sum(self):
        return round(sum(s for lv in self.tps for _, s in lv), 8)


def _wire_prot(monkeypatch, ex):
    monkeypatch.setattr(bridge, "run_cmd", ex.run_cmd)
    monkeypatch.setattr(bridge, "query_rows", lambda *a: [dict(x) for x in ex.algos])
    monkeypatch.setattr(bridge, "place_tp_legs",
                        lambda inst, side, levels, tick_sz=0.0: (ex.tps.append(levels) or (True, "限价")))


def test_runner_reserves_tail(monkeypatch):
    ex = _Ex()
    _wire_prot(monkeypatch, ex)
    bridge.place_protection("SOL-USDT-SWAP", "long", 6.0, 98.0, 101.0, 102.0, 1.0, execute=True,
                            tick_sz=0.01, tp3=None, stages=[99.0], runner_tail_frac=1.0 / 3.0)
    assert ex.tp_sum() == 4.0    # 6 - 2 尾仓：只有 4 张分给 TP1/TP2
    assert ex.sl_sum() == 6.0    # 止损仍覆盖全仓 6 张（尾仓不裸奔）


def test_non_runner_splits_full_position(monkeypatch):
    ex = _Ex()
    _wire_prot(monkeypatch, ex)
    bridge.place_protection("SOL-USDT-SWAP", "long", 6.0, 98.0, 101.0, 102.0, 1.0, execute=True,
                            tick_sz=0.01, tp3=None, stages=[99.0], runner_tail_frac=0.0)
    assert ex.tp_sum() == 6.0    # 非 runner：全仓分给 TP
    assert ex.sl_sum() == 6.0


# ============ ④ runner 端到端：穿线 + build_commands + 对账留尾仓（含"下轮对账/重启"时点） ============

def test_runner_tail_lots_helper():
    assert bridge.runner_tail_lots(6, 1, True) == 2.0     # floor(6/3)
    assert bridge.runner_tail_lots(6, 1, False) == 0.0    # 非 runner
    assert bridge.runner_tail_lots(2, 1, True) == 0.0     # floor(0.66)=0，留不出整手
    assert bridge.runner_tail_lots(1, 1, True) == 0.0


def test_build_commands_carries_runner():
    dec = {"order_type": "突破单", "order_direction": "做多", "entry_price": 100.0, "stop_loss_price": 98.0,
           "take_profit_price": 101.0, "take_profit_price_2": 102.0, "trade_confidence": 60,
           "runner": True, "runner_atr": 0.5}
    _, d = bridge.build_commands(dec, "SOL-USDT-SWAP", 50, 25, 1.0, 1.0, 0.01)
    assert d["runner"] is True and d["runner_atr"] == 0.5          # runner 进了 detail（→record_* 存进 state）
    _, d2 = bridge.build_commands(dict(dec, runner=False, runner_atr=None), "SOL-USDT-SWAP", 50, 25, 1.0, 1.0, 0.01)
    assert d2["runner"] is False


def test_register_threads_runner_to_pending(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: (None, 0.0))
    trade = {"symbol": "SOL", "outcome": "trade", "setup": "H2", "system": "crypto",
             "plan": {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 70.0,
                      "take_profit_price": 71.5, "take_profit_price_2": 72.0, "take_profit_price_3": None,
                      "estimated_win_rate": 50, "trade_confidence": 60, "tier": "确认",
                      "runner": True, "runner_atr": 0.4}}
    st = cycle.register_rule_setups([trade], now=1000.0)["SOL-USDT-SWAP"]
    assert st["runner"] is True and st["runner_atr"] == 0.4        # runner 穿进待触发单（→ dec → detail → state）


# —— 对账：runner 位的止盈只覆盖「持仓 − 固定尾仓」，稳态不 churn；重启后同样（rec 从 state 读） ——

import importlib.util   # noqa: E402

INST = "SOL-USDT-SWAP"


@pytest.fixture
def tg(monkeypatch, tmp_path):
    import pathlib
    root = pathlib.Path(bridge.__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("trade_guard_r326", root / "trade_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "trade_state.json")
    monkeypatch.setattr(mod, "BASE", tmp_path)
    return mod


class _FakeEx:
    def __init__(self, positions, algos, orders, fills):
        self.positions, self.algos, self.orders, self.fills = positions, algos, orders, fills
        self.tps, self.cancelled = [], []

    def okx_json(self, *a, timeout=60):
        if a[:2] == ("account", "positions"):
            return [dict(p) for p in self.positions]
        if a[:3] == ("swap", "algo", "orders"):
            return [dict(x) for x in self.algos]
        if a[:2] == ("swap", "orders"):
            return [dict(o) for o in self.orders]
        if a[:2] == ("swap", "fills"):
            return list(self.fills)
        return None

    def okx(self, *a, timeout=60):
        if a[:2] == ("swap", "cancel"):
            self.cancelled.append(a[a.index("--ordId") + 1])
        return True, ""

    def run_cmd(self, cmd):
        return True


def _wire_tg(monkeypatch, tg, ex):
    monkeypatch.setattr(tg, "_okx_json", ex.okx_json)
    monkeypatch.setattr(tg, "_okx", ex.okx)
    monkeypatch.setattr(tg, "position_owner", lambda inst, p: "system")
    monkeypatch.setattr(tg, "is_system_order", lambda o: True)
    monkeypatch.setattr(bridge, "run_cmd", ex.run_cmd)
    # reconcile 内部 `from pa_agent_bridge_live_soxl import place_tp_legs`，要 patch bridge 上的属性
    monkeypatch.setattr(bridge, "place_tp_legs",
                        lambda inst, side, levels, tick_sz=0.0: (ex.tps.append(levels) or (True, "限价")))


def _tp_order(oid, px, sz):
    return {"ordId": oid, "posSide": "long", "side": "sell", "ordType": "limit", "px": px, "sz": sz,
            "accFillSz": "0", "state": "live", "tag": "CLI", "reduceOnly": "true", "cTime": "1000"}


def _runner_rec(tg, sz=6):
    tg.save_state({"positions": {f"{INST}|long": {
        "instId": INST, "posSide": "long", "sz": sz, "entry": 100.0, "sl": 98.0,
        "tp1": 101.0, "tp2": 102.0, "tp3": None, "stages": [], "stages_placed": True, "tp_done": 0,
        "runner": True, "runner_atr": 0.5}}})


POS = {"posSide": "long", "pos": "6", "avgPx": "100", "margin": "10", "cTime": "1000"}
SL_ALGO = {"algoId": "s1", "posSide": "long", "slTriggerPx": "98.0", "sz": "6", "state": "live",
           "tag": "CLI", "cTime": "2000"}


def test_reconcile_resplits_runner_to_tp_cover(monkeypatch, tg):
    # r3.26 残留态：止盈腿覆盖全仓 6（3+3）。对账应重分成「持仓 6 − 尾仓 2 = 4」，尾仓留给 ATR 跟踪。
    ex = _FakeEx([POS], [SL_ALGO], [_tp_order("t1", "101.0", "3"), _tp_order("t2", "102.0", "3")], [])
    _wire_tg(monkeypatch, tg, ex)
    _runner_rec(tg)
    tg.reconcile_algos(INST, lambda m: None, 1.0)
    assert ex.tps and round(sum(s for _, s in ex.tps[-1]), 8) == 4.0   # 只覆盖 4 张（留 2 张尾仓）


def test_reconcile_no_churn_when_tail_already_reserved(monkeypatch, tg):
    # 稳态：止盈腿已是 4（= 持仓 6 − 尾仓 2）。对账不应再撤、不应重挂（否则每轮 churn、尾仓反复被动）。
    ex = _FakeEx([POS], [SL_ALGO], [_tp_order("t1", "101.0", "2"), _tp_order("t2", "102.0", "2")], [])
    _wire_tg(monkeypatch, tg, ex)
    _runner_rec(tg)
    tg.reconcile_algos(INST, lambda m: None, 1.0)
    assert ex.tps == [] and ex.cancelled == []                        # 没重挂、没撤止盈腿
