"""2026-11-30 r3.3：交易总额度 500（手动仓不占）；手动仓没有止损时挂只防爆仓的兜底止损；每分钟的快速检查入口。
用户原话：“我总共给你500的额度”（选“交易总额度 500 USDT”）、“我自己操作会存在保护来不及挂的情况”“多空双爆”（选“只防爆仓”）。
所有 OKX 调用都打桩。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import auto_trade_cycle as cycle
from test_r32_staged_exits import FakeEx, _wire, tg  # noqa: F401  （tg 是 fixture）

ROOT = Path(__file__).resolve().parents[1]
INST = "SOXL-USDT-SWAP"
MANUAL_FILL = {"posSide": "long", "side": "buy", "tag": "", "ts": "1000", "fillPx": "100"}   # 用户在 App 里开的
POS = {"posSide": "long", "pos": "3", "avgPx": "100", "margin": "10", "cTime": "1000", "liqPx": "90",
       "mgnMode": "cross"}


def test_guard_price_only_near_liquidation(tg):  # noqa: F811
    assert tg._manual_guard_px("long", 100.0, 90.0, 100.5, 0.01) == 92.5             # 开仓到强平的 75% 处
    assert tg._manual_guard_px("short", 100.0, 110.0, 99.5, 0.01) == 107.5
    assert tg._manual_guard_px("long", 100.0, 90.0, 92.0, 0.01) == 91.0              # 现价已越过：退到现价和强平中间
    assert tg._manual_guard_px("long", 100.0, 90.0, 90.0, 0.01) is None              # 已经贴着强平价
    assert tg._manual_guard_px("long", 100.0, None, 100.5, 0.01) is None             # 拿不到强平价
    assert tg._manual_guard_px("long", 100.0, 101.0, 100.5, 0.01) is None            # 强平价不对劲（在开仓价上方）


def test_manual_position_without_stop_gets_a_backstop(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[MANUAL_FILL], price=100.5)
    _wire(monkeypatch, tg, ex)
    logs = []
    tg.protect_manual_positions(INST, logs.append, 0.01)
    assert ex.sls() == [(92.5, 3.0)]
    cmd = ex.placed[0]
    assert cmd[cmd.index("--tdMode") + 1] == "cross" and "--reduceOnly" in cmd       # 按用户仓位的保证金模式
    rec = tg.load_state()["manual_guard"][f"{INST}|long"]
    assert rec["px"] == 92.5 and rec["kind"] == "兜底" and "兜底止损 92.5" in logs[-1]
    # 下一轮：仓位加到 5 张、强平价挪到 95（用户加了仓）→ 兜底止损跟着改
    ex.positions = [dict(POS, pos="5", liqPx="95")]
    tg.protect_manual_positions(INST, logs.append, 0.01)
    assert ex.sls() == [(96.25, 5.0)]


def test_user_stop_replaces_the_backstop_and_user_orders_are_never_touched(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[MANUAL_FILL], price=100.5)
    _wire(monkeypatch, tg, ex)
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    ex.algos.append({"instId": INST, "side":"sell", "ordType":"conditional", "slOrdPx":"-1", "slTriggerPxType":"last", "tdMode":"cross", "algoId": "user1", "posSide": "long", "slTriggerPx": "95", "sz": "3", "state": "live", "tag": ""})
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    assert [a["algoId"] for a in ex.algos] == ["user1"]                               # 系统那张撤掉，用户的留着
    assert "algoId" not in (tg.load_state().get("manual_guard") or {}).get(f"{INST}|long", {})   # r3.4：只留最有利价格
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    assert not [c for c in ex.calls if "user1" in c]                                  # 用户的单从来不碰


def test_system_positions_are_left_to_the_normal_guard(monkeypatch, tg):  # noqa: F811
    ex = FakeEx(positions=[POS], fills=[dict(MANUAL_FILL, tag="CLI")], price=100.5)   # 系统开的仓
    _wire(monkeypatch, tg, ex)
    tg.protect_manual_positions(INST, lambda m: None, 0.01)
    assert not ex.placed


def test_manual_positions_do_not_use_the_system_quota(monkeypatch):
    monkeypatch.setattr(cycle, "_owner", lambda inst, q: "manual" if q.get("who") == "me" else "system")
    pos = [{"inst": INST, "margin": 120.0, "who": "me"}, {"inst": "BTC-USDT-SWAP", "margin": 40.0},
           {"margin": 7.0}]
    assert cycle._system_used_margin(pos) == 47.0
    assert cycle.MAX_TOTAL_MARGIN == 500.0


def test_minute_runner_picks_pool_instruments_with_positions():
    spec = importlib.util.spec_from_file_location("manual_guard", ROOT / "ops" / "manual_guard.py")
    mg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mg)
    rows = [{"instId": INST, "pos": "3"}, {"instId": INST, "pos": "1"}, {"instId": "XYZ-USDT-SWAP", "pos": "2"},
            {"instId": "BTC-USDT-SWAP", "pos": "0"}]
    assert mg.held_pool_insts(rows, {INST, "BTC-USDT-SWAP"}) == [INST]
