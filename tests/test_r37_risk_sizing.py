"""2026-11-30 r3.7：按风险定仓位。用户原话：“总仓位不变的情况下，你可以动态调整每个标的的购买量，不再限制”“1%，批准r3.7”。
总额度 500 不变；确认单每单打到结构止损（含成本）最多亏 1%（5 USDT），档位系数折算；保证金 = 能亏的钱 ÷ (杠杆 × (止损距离 +
亏损侧成本))，单笔不超过 200。审查修正：张数由桥接按它自己的价格和杠杆算（周期只给能亏的钱和保证金上限）。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge

DEC = {"order_direction": "做多", "entry_price": 100.0, "stop_loss_price": 99.2, "take_profit_price": 101.0,
       "take_profit_price_2": 101.6, "trade_confidence": 60, "cost_loss_pct": 0.0012, "order_type": "突破单"}


def _loss(m, lev, dist, cost=0.0012):
    return m * lev * (dist + cost)


R = cycle.MAX_TOTAL_MARGIN * cycle.RISK_PER_TRADE_PCT   # 确认单能亏的钱（r3.9 起 7.5）


def test_risk_margin_estimate_equalises_the_loss_at_the_stop():
    assert R == pytest.approx(20.0)                                                       # r3.10：总额度 500 的 4%
    m, lev, risk, dist = cycle.risk_margin(DEC, True, cycle.RULES_MARGIN_FACTOR)          # 确认单
    assert risk == pytest.approx(R) and dist == pytest.approx(0.008)
    assert _loss(m, lev, dist) == pytest.approx(R, rel=1e-3)                              # 打到止损（含成本）亏 R
    assert cycle.risk_margin(DEC, True, cycle.RULES_TRIAL_MARGIN_FACTOR)[2] == pytest.approx(R / 4)   # 试仓
    assert cycle.risk_margin(DEC, True, cycle.RANGE_MARGIN_FACTOR)[2] == pytest.approx(R / 2)         # 区间
    wide = cycle.risk_margin(dict(DEC, stop_loss_price=97.0), True, cycle.RULES_MARGIN_FACTOR)
    assert _loss(wide[0], wide[1], wide[3]) == pytest.approx(R, rel=1e-3)                 # 止损宽：仓位小，亏损一样
    assert wide[0] * wide[1] < m * lev
    for bad in (dict(DEC, stop_loss_price=100.0), dict(DEC, stop_loss_price=100.5),      # 止损在错的一侧
                dict(DEC, entry_price=float("nan")), dict(DEC, stop_loss_price=None)):
        assert cycle.risk_margin(bad, True, 0.5) is None
    assert cycle.risk_margin(DEC, True, 0) is None
    assert cycle.MAX_TOTAL_MARGIN == 500.0


def test_single_trade_cap(monkeypatch):
    monkeypatch.setattr(cycle, "RISK_PER_TRADE_PCT", 1.0)                                 # 夸大风险：单笔被 200 封顶
    assert cycle.risk_margin(DEC, True, cycle.RULES_MARGIN_FACTOR)[0] == cycle.MAX_TRADE_MARGIN


def _detail(dec, live=None, risk=5.0, max_margin=200.0):
    _cmds, d = bridge.build_commands(dec, "X-USDT-SWAP", 1.0, 1.0, 1.0, 0.01, 0.01, force_market=live is not None,
                                     live_px=live, risk_usdt=risk, max_margin=max_margin)
    return d


def test_bridge_sizes_from_its_own_price_across_a_leverage_tier_edge():
    # 审查发现：空单计划 100.00 / 止损 100.30，现价 100.00 落在 0.3% 那档（高杠杆）、99.99 落在下一档——
    # 原来周期按 99.99 定了保证金、桥接按 100.00 的杠杆下单，打到止损亏 21 USDT。现在桥接自己算，两边都约 5
    short = dict(DEC, order_direction="做空", entry_price=100.0, stop_loss_price=100.3, take_profit_price=99.6,
                 take_profit_price_2=99.4)
    a, b = _detail(short, live=100.0), _detail(short, live=99.99)
    assert a["lever"] != b["lever"]
    for d in (a, b):
        assert 4.8 <= d["risk_usdt"] <= 5.0 + 1e-9


def test_bridge_chase_and_fall_back():
    chased = _detail(DEC, live=100.24)                                                    # 追高 0.3R：按实际价算，照样约 5
    assert 4.8 <= chased["risk_usdt"] <= 5.0 + 1e-9
    back = _detail(DEC, live=99.5)                                                        # 回落到计划价和止损之间：不放大
    assert back["risk_usdt"] < 5.0
    assert back["sz"] * 99.5 <= _detail(DEC)["sz"] * 100.0 + 0.01 * 100.0                # 名义价值不比计划大
    assert bridge.too_close_to_stop(99.25, 99.2, 0.003) and not bridge.too_close_to_stop(99.5, 99.2, 0.003)


def test_bridge_respects_max_margin_and_old_path():
    d = _detail(dict(DEC, stop_loss_price=99.8), max_margin=10.0)
    assert d["margin_usdt"] == pytest.approx(10.0) and d["risk_usdt"] < 5.0              # 额度只剩 10：缩小
    _cmds, old = bridge.build_commands(DEC, "X-USDT-SWAP", 50.0, 25.0, 1.0, 0.01, 0.01)  # 不给 risk：老办法（固定保证金）
    assert old["margin_usdt"] == 50.0


def _wire_guards(monkeypatch, tmp_path, stdout, avail=1000.0, used=0.0):
    for name, val in (("BASE", tmp_path), ("LOG", tmp_path / "auto_trade.log"),
                      ("TRADE_JOURNAL", tmp_path / "trade_journal.jsonl")):
        monkeypatch.setattr(cycle, name, val)
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.004)
    monkeypatch.setattr(cycle, "lev_multiplier", lambda *a: 1.0)
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "all_positions", lambda: [])
    monkeypatch.setattr(cycle, "_system_used_margin", lambda all_pos: used)
    monkeypatch.setattr(cycle, "usdt_avail", lambda: avail)
    calls = []
    monkeypatch.setattr(cycle, "run", lambda cmd, timeout=300: calls.append(cmd) or SimpleNamespace(
        returncode=0, stdout=stdout, stderr=""))
    return calls


def _arg(cmd, k):
    return float(cmd[cmd.index(k) + 1])


def test_guards_hand_the_risk_to_the_bridge_and_record_what_it_used(monkeypatch, tmp_path):
    out = '决策详情： {"lever": "17", "margin_usdt": 23.5, "sz": 1.0, "risk_usdt": 4.97}\nTRIGGER_ALGO_ID=A1\n'
    calls = _wire_guards(monkeypatch, tmp_path, out)
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    r = cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True, risk_factor=0.5)
    cmd = calls[0]
    assert _arg(cmd, "--risk-usdt") == pytest.approx(R) and _arg(cmd, "--max-margin") == pytest.approx(200.0)
    assert _arg(cmd, "--min-risk-pct") == cycle.MIN_RISK_PCT
    assert r.new_margin == pytest.approx(23.5)                                            # 按桥接实际用的记
    row = json.loads((tmp_path / "trade_journal.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["margin"] == pytest.approx(23.5) and row["risk_usdt"] == pytest.approx(4.97)
    assert row["risk_target"] == pytest.approx(R)
    assert "按风险定仓" in (tmp_path / "auto_trade.log").read_text(encoding="utf-8")
    assert "cap" not in sol


def test_guards_shrink_to_the_room_left_or_skip(monkeypatch, tmp_path):
    out = 'TRIGGER_ALGO_ID=A1\n'                                                         # 桥接没打出保证金：按上限记
    calls = _wire_guards(monkeypatch, tmp_path, out, used=480.0)
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    r = cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True, risk_factor=0.5)
    assert _arg(calls[0], "--max-margin") == pytest.approx(20.0) and r.new_margin == pytest.approx(20.0)
    calls2 = _wire_guards(monkeypatch, tmp_path, out, used=498.0)                         # 只剩 2：不做
    assert cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True,
                                    risk_factor=0.5) is None and not calls2


def test_callers_pass_their_tier_factor(monkeypatch, tmp_path):
    seen = []

    def fake_guards(sym, dec, dec_path, lm, sm, tier, **kw):
        seen.append(kw.get("risk_factor"))
        return SimpleNamespace(stdout="TRIGGER_ALGO_ID=T1\nRANGE_ORD_ID=R1\n", new_margin=12.5)

    monkeypatch.setattr(cycle, "guards_and_execute", fake_guards)
    monkeypatch.setattr(cycle, "_rule_order_context", lambda sym, st, kind: (DEC, tmp_path / "d.json", "币-提前", 0.25))
    monkeypatch.setattr(cycle, "_range_decision_file", lambda sym, plan: (DEC, tmp_path / "r.json"))
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    st = {"side": "long", "entry": 100.0, "stop": 99.2}
    assert cycle.place_rule_trigger(sol, st) == ("T1", 12.5)
    assert cycle.execute_rule_setup(sol, st)
    assert cycle.place_range_order(sol, {"order_direction": "做多"}) == ("R1", 12.5)
    assert seen == [0.25, 0.25, cycle.RANGE_MARGIN_FACTOR]


def test_journal_records_setup_for_attribution(monkeypatch, tmp_path):
    # A3 前置（2026-12-01）：trade_journal 记 setup（+ r3.23 两档的 range_tier），成交才能按 setup（H1/H2/区间…）
    # 归因、回算 per-setup 胜率。纯加字段、不改任何下单行为。
    import json
    _wire_guards(monkeypatch, tmp_path, "TRIGGER_ALGO_ID=A1\n")
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    cycle.guards_and_execute(sol, dict(DEC, setup="H2"), tmp_path / "d.json", 50.0, 25.0, "币-确认",
                             trigger_entry=True, risk_factor=0.5)
    rows = [json.loads(x) for x in (tmp_path / "trade_journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["setup"] == "H2" and rows[-1]["tier"] == "币-确认" and rows[-1]["range_tier"] is None
    # 区间单：setup=区间 + range_tier 记内 / 边缘档
    cycle.guards_and_execute(sol, {"order_direction": "做多", "entry_price": 100.0, "stop_loss_price": 99.2,
                                   "take_profit_price": 101.0, "order_type": "区间单", "setup": "区间",
                                   "range_tier": "edge"}, tmp_path / "r.json", 25.0, 12.5, "币-区间",
                             range_entry=True, risk_factor=0.25)
    rows = [json.loads(x) for x in (tmp_path / "trade_journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["setup"] == "区间" and rows[-1]["range_tier"] == "edge" and rows[-1]["entry_mode"] == "range"
