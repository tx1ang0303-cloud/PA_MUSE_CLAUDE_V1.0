"""2026-11-29 r2.4（用户批准「1和2都修改」）：
1. 止盈改限价挂单（maker），手续费按盈利/亏损两种出场分开算；
2. 币按 15m 波动从币池轮换。
所有 OKX 调用都打桩，不连交易所。"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge
from pa_agent.util import trade_metrics as tm

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


# ── 1a. 成本分两侧 ──────────────────────────────────────────────────────────

def _plan(entry, stop, tp1, win):
    return {"order_type": "限价单", "order_direction": "做多", "entry_price": entry,
            "stop_loss_price": stop, "take_profit_price": tp1,
            "take_profit_price_2": tp1 + (tp1 - entry), "estimated_win_rate": win}


def test_cost_constants():
    assert tm.COST_WIN_PCT == pytest.approx(0.0005) and tm.COST_LOSS_PCT == pytest.approx(0.0009)
    win, loss = tm.trade_costs(100.0)
    assert win == pytest.approx(0.05) and loss == pytest.approx(0.09)
    assert tm.trade_costs(None) == (0.0, 0.0)


def test_asymmetric_equation():
    # 止损 0.3、RR 1.5、胜率 50%：两侧都按 0.1 扣是 −0.025（否），分两侧 0.05/0.09 是 +0.005（过）
    assert not tm.passes_trader_equation(50, risk=0.3, reward=0.45, cost=0.1)
    assert tm.passes_trader_equation(50, risk=0.3, reward=0.45, cost=0.05, cost_loss=0.09)
    assert not tm.passes_trader_equation(50, risk=0.3, reward=0.45, cost=0.05, cost_loss=0.2)


def test_marginal_plan_now_passes_with_costs(monkeypatch):
    monkeypatch.setenv(tm.EQUATION_COSTS_ENV, "1")
    errs = tm.validate_order_trade_metrics(_plan(100.0, 99.7, 100.45, 50), apply_rr_cap_adjustment=False)
    assert not [e for e in errs if "trader equation" in e or "stop distance" in e]
    # RR 1.3、胜率 50% 仍然否（实盘 SOL 那单）
    errs = tm.validate_order_trade_metrics(_plan(100.0, 99.67, 100.429, 50), apply_rr_cap_adjustment=False)
    eq = [e for e in errs if "trader equation" in e]
    assert eq and "0.05%/0.09% round-trip cost on win/loss" in eq[0]


# ── 1b. 桥接：止盈挂单 ─────────────────────────────────────────────────────

class FakeOKX:
    """记录命令；按规则决定哪些 post_only 单“挂上”。"""

    def __init__(self, rest=(), reject_reduce_only=False, orders_fail=0, algos_fail=False):
        self.cmds, self.rest, self.reject_ro = [], set(rest), reject_reduce_only
        self.orders_fail, self.algos_fail = orders_fail, algos_fail
        self.orders, self.algos = [], []

    def run(self, cmd):
        self.cmds.append(cmd)
        args = dict(zip(cmd[::1], cmd[1::1]))
        if "post_only" in cmd:
            if self.reject_ro and "--reduceOnly" in cmd:
                return False
            px = float(args["--px"])
            if px in self.rest:
                self.orders.append({"ordId": f"o{len(self.orders)}", "ordType": "post_only",
                                    "side": args["--side"], "posSide": args["--posSide"],
                                    "px": str(px), "sz": args["--sz"], "accFillSz": "0", "state": "live"})
            return True
        if "algo" in cmd:
            leg = {"algoId": f"a{len(self.algos)}", "posSide": args["--posSide"], "sz": args["--sz"],
                   "state": "live"}
            if "--tpTriggerPx" in cmd:
                leg["tpTriggerPx"] = args["--tpTriggerPx"]
            if "--slTriggerPx" in cmd:
                leg["slTriggerPx"] = args["--slTriggerPx"]
            self.algos.append(leg)
            return True
        return True

    def query(self, *args):
        if args[:2] == ("swap", "orders"):
            if self.orders_fail > 0:
                self.orders_fail -= 1
                return None
            return list(self.orders)
        if args[:3] == ("swap", "algo", "orders"):
            return None if self.algos_fail else list(self.algos)
        return None


def _kinds(f):
    return ["limit" if "post_only" in c else ("tp_algo" if "--tpTriggerPx" in c else "sl_algo") for c in f.cmds]


def test_tp_legs_rest_as_maker_limits():
    f = FakeOKX(rest={70.3, 70.1})
    ok, how = bridge.place_tp_legs("SOL-USDT-SWAP", "short", [(70.3, 10.0), (70.1, 10.0)], 0.01,
                                   run=f.run, query=f.query)
    assert ok and how == "限价 70.3、限价 70.1"
    assert _kinds(f) == ["limit", "limit"]
    c = f.cmds[0]
    assert c[c.index("--side") + 1] == "buy" and "--reduceOnly" in c   # 空单止盈 = buy + short，只减仓


def test_tp_leg_falls_back_to_conditional_when_post_only_cancelled():
    f = FakeOKX(rest={70.1})                      # TP1 70.3 的 post_only 被交易所撤掉（价格已越过）
    ok, how = bridge.place_tp_legs("SOL-USDT-SWAP", "short", [(70.3, 10.0), (70.1, 10.0)], 0.01,
                                   run=f.run, query=f.query)
    assert ok and "条件单 70.3" in how and "限价 70.1" in how
    assert _kinds(f) == ["limit", "limit", "tp_algo"]


def test_tp_leg_retries_without_reduce_only_flag():
    f = FakeOKX(rest={70.3}, reject_reduce_only=True)
    ok, how = bridge.place_tp_legs("SOL-USDT-SWAP", "short", [(70.3, 10.0)], 0.01, run=f.run, query=f.query)
    assert ok and how == "限价 70.3"
    assert "--reduceOnly" in f.cmds[0] and "--reduceOnly" not in f.cmds[1]


def test_tp_query_failure_does_not_double_place():
    f = FakeOKX(rest={70.3}, orders_fail=2)
    ok, how = bridge.place_tp_legs("SOL-USDT-SWAP", "short", [(70.3, 10.0)], 0.01, run=f.run, query=f.query)
    assert not ok and _kinds(f) == ["limit"]      # 不确定有没有挂上时，不补条件单（防重复）


def test_tp_limit_switch_off_uses_conditionals(monkeypatch):
    monkeypatch.setattr(bridge, "TP_LIMIT_ORDERS", False)
    f = FakeOKX()
    ok, how = bridge.place_tp_legs("SOL-USDT-SWAP", "short", [(70.3, 10.0), (70.1, 10.0)], 0.01,
                                   run=f.run, query=f.query)
    assert ok and _kinds(f) == ["tp_algo", "tp_algo"]


def test_place_protection_stop_first(monkeypatch):
    f = FakeOKX(rest={70.3, 70.1})
    monkeypatch.setattr(bridge, "run_cmd", f.run)
    monkeypatch.setattr(bridge, "query_rows", f.query)
    ok, method = bridge.place_protection("SOL-USDT-SWAP", "short", 20.0, 70.8, 70.3, 70.1, 0.01,
                                         execute=True, tick_sz=0.01)
    assert ok and method.startswith("止损条件单 1 段 + 止盈 限价")   # r3.2 起写明止损几段
    assert _kinds(f) == ["sl_algo", "limit", "limit"]
    assert f.algos[0]["sz"] == "20.0"


def test_is_close_order():
    assert bridge.is_close_order({"side": "sell", "posSide": "long"})
    assert bridge.is_close_order({"side": "buy", "posSide": "short"})
    assert not bridge.is_close_order({"side": "buy", "posSide": "long"})
    assert bridge.is_close_order({"side": "buy", "posSide": "long", "reduceOnly": "true"})


# ── 1c. 防护（真实 trade_guard，打桩 OKX）────────────────────────────────────

@pytest.fixture
def tg(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("trade_guard_real", ROOT / "trade_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "trade_state.json")
    return mod


def _wire(monkeypatch, tg, positions, orders, algos, price=100.0):
    calls = []

    def okx_json(*args, timeout=60):
        if args[:2] == ("account", "positions"):
            return positions
        if args[:2] == ("swap", "orders"):
            return orders
        if args[:3] == ("swap", "algo", "orders"):
            return algos
        if args[:2] == ("market", "ticker"):
            return [{"last": str(price)}]
        if args[:2] == ("swap", "fills"):   # r3.0：这些都是系统开的仓（开仓成交带 tag=CLI）
            return [{"posSide": p["posSide"], "side": "buy" if p["posSide"] == "long" else "sell",
                     "tag": "CLI", "ts": p.get("cTime") or "0"} for p in positions]
        return None

    def okx(*args, timeout=60):
        calls.append(args)
        return True, ""
    monkeypatch.setattr(tg, "_okx_json", okx_json)
    monkeypatch.setattr(tg, "_okx", okx)
    monkeypatch.setattr(bridge, "okx_json", okx_json)
    return calls


def test_stale_cleanup_keeps_take_profit_orders(monkeypatch, tg):
    old = str((time.time() - 5 * 3600) * 1000)
    orders = [{"ordId": "tp1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "103",
               "cTime": old, "state": "live"},
              {"ordId": "entry", "ordType": "limit", "side": "buy", "posSide": "long", "px": "99",
               "cTime": old, "state": "live"}]
    calls = _wire(monkeypatch, tg, [], orders, [])
    assert tg.cancel_stale_orders("X-USDT-SWAP", lambda m: None) == ["entry"]
    assert all("tp1" not in c for c in calls)


def test_attach_counts_limit_take_profit_as_protected(monkeypatch, tg):
    pos = [{"posSide": "long", "pos": "2", "avgPx": "100", "margin": "10", "cTime": "1"}]
    orders = [{"ordId": "tp1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "103",
               "sz": "1", "state": "live"}]
    algos = [{"algoId": "sl", "posSide": "long", "slTriggerPx": "99", "sz": "2", "state": "live"}]
    _wire(monkeypatch, tg, pos, orders, algos)
    ran = []
    monkeypatch.setattr(bridge, "run_cmd", lambda c: ran.append(c) or True)
    assert tg.attach_missing_oco("X-USDT-SWAP", 0.01, lambda m: None) == []
    assert ran == []                               # 有止损条件单 + 止盈挂单 = 已保护，不重复挂


def test_reconcile_cancels_orphan_take_profit_and_resizes(monkeypatch, tg):
    logs = []
    # 空仓那一侧的止盈挂单是孤儿；多单持仓 4 张但止盈腿合计只有 2 张（持仓后来又成交长大）→ 按原价位重挂
    pos = [{"posSide": "long", "pos": "4", "avgPx": "100", "margin": "10", "cTime": "1000"}]
    orders = [{"ordId": "orph", "ordType": "post_only", "side": "buy", "posSide": "short", "px": "97",
               "sz": "1", "accFillSz": "0", "cTime": "2000", "state": "live"},
              {"ordId": "tp1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "103",
               "sz": "1", "accFillSz": "0", "cTime": "2000", "state": "live"},
              {"ordId": "tp2", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "105",
               "sz": "1", "accFillSz": "0", "cTime": "2000", "state": "live"}]
    algos = [{"algoId": "sl", "posSide": "long", "slTriggerPx": "99", "sz": "4", "state": "live",
              "cTime": "2000"}]
    calls = _wire(monkeypatch, tg, pos, orders, algos)
    placed = []
    monkeypatch.setattr(bridge, "place_tp_legs", lambda inst, side, levels, tick_sz=0.0: (
        placed.append((side, levels)) or (True, "限价")))
    tg.reconcile_algos("X-USDT-SWAP", logs.append, 0.01)
    cancelled = [c[c.index("--ordId") + 1] for c in calls if c[:2] == ("swap", "cancel")]
    assert cancelled == ["orph", "tp1", "tp2"]
    assert placed == [("long", [(103.0, 2.0), (105.0, 2.0)])]
    assert any("撤孤儿止盈挂单 orph" in m for m in logs)


def test_reconcile_leaves_partially_filled_tp_alone(monkeypatch, tg):
    # TP1 部分成交：持仓 3 张，止盈腿剩余合计 1（2−1）+ 2 = 3 → 对得上，不动
    pos = [{"posSide": "long", "pos": "3", "avgPx": "100", "margin": "10", "cTime": "1000"}]
    orders = [{"ordId": "tp1", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "103",
               "sz": "2", "accFillSz": "1", "cTime": "2000", "state": "partially_filled"},
              {"ordId": "tp2", "ordType": "post_only", "side": "sell", "posSide": "long", "px": "105",
               "sz": "2", "accFillSz": "0", "cTime": "2000", "state": "live"}]
    algos = [{"algoId": "sl", "posSide": "long", "slTriggerPx": "99", "sz": "3", "state": "live",
              "cTime": "2000"}]
    calls = _wire(monkeypatch, tg, pos, orders, algos)
    monkeypatch.setattr(bridge, "place_tp_legs", lambda *a, **k: pytest.fail("不应重挂"))
    tg.reconcile_algos("X-USDT-SWAP", lambda m: None, 0.01)
    assert not [c for c in calls if c[:2] == ("swap", "cancel")]


def test_cycle_same_side_check_ignores_take_profit(monkeypatch, tmp_path):
    # 周期的“已有同向挂单”不能把止盈挂单当成入场单
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    i = src.index("orders = trade_guard.open_orders(inst)")
    assert "is_close_order(o)" in src[i:i + 800]


# ── 2. 币按波动轮换 ────────────────────────────────────────────────────────

@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    return tmp_path


def test_rotate_crypto_picks_most_volatile(monkeypatch, sandbox):
    atr = {"BTC": 0.0014, "ETH": 0.0019, "SOL": 0.0031, "XRP": 0.0042, "DOGE": 0.0050,
           "AVAX": 0.0028, "LINK": None, "BNB": 0.0012}
    losses = {"DOGE": 2}                           # DOGE 波动最大但连亏暂停 → 跳过，下一个顶上
    monkeypatch.setattr(cycle, "CRYPTO_SLOTS", 3)   # r3.8 起 5 个；这里验证排序和收够就停（按原来 3 个的数据）
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: atr[inst.split("-")[0]])
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst: losses.get(inst.split("-")[0], 0))
    picks = [s["symbol"] for s in cycle.rotate_crypto()]
    assert picks == ["XRP", "SOL", "AVAX"]
    text = (sandbox / "auto_trade.log").read_text(encoding="utf-8")
    assert "币按 15m 波动排序：DOGE 0.500%, XRP 0.420%, SOL 0.310%" in text
    assert "暂停开新仓" in text and "BTC" not in text.split("排序：")[1].split("\n", 1)[1]


def test_rotate_crypto_fewer_when_market_quiet(monkeypatch, sandbox):
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.0021 if inst.startswith("ETH") else 0.0010)
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst: 0)
    assert [s["symbol"] for s in cycle.rotate_crypto()] == ["ETH"]   # 只有 1 个波动够，就只分析 1 个


def test_symbols_for_pa_limit_stops_early(monkeypatch, sandbox):
    seen = []
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: seen.append(inst) or 0.003)
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst: 0)
    syms = [cycle.POOL_BY_SYMBOL[n] for n in ("SOL", "ETH", "BTC", "XRP")]
    assert [s["symbol"] for s in cycle.symbols_for_pa(syms, limit=2)] == ["SOL", "ETH"]
    assert seen == ["SOL-USDT-SWAP", "ETH-USDT-SWAP"]


def test_version_bumped():
    assert cycle.CONFIG_VERSION >= "2026-11-29-r2.4"
