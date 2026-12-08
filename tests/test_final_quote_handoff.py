"""A polled entry must still qualify at the price it can cross in the book."""
import json
import sys
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import brooks_rules as rules
import pa_agent_bridge_live_soxl as bridge


INST = "SOL-USDT-SWAP"


def decision(long=True, *, stop=None, tp=None, pullback=False):
    return {"order_type": "市价单", "order_direction": "做多" if long else "做空",
            "trade_confidence": 60, "entry_price": 100., "pullback": pullback,
            "stop_loss_price": stop if stop is not None else (99. if long else 101.),
            "take_profit_price": tp if tp is not None else (103. if long else 97.),
            "take_profit_price_2": 104. if long else 96.,
            "cost_win_pct": .0008, "cost_loss_pct": .0012}


def invoke(monkeypatch, tmp_path, dec, bid, ask, *, guarded=True, first=100., max_lever=5, receipt=None):
    import range_order_intent as intent
    db = tmp_path / "market.sqlite3"
    dec = dict(dec, market_send_db=str(db), market_client_id=intent.prepare(db, prefix="mk"))
    path = tmp_path / "decision.json"
    path.write_text(json.dumps({"symbol": "SOL", "stage2_terminal": {"outcome": "trade"},
                                "stage2_decision": dec}), encoding="utf-8")
    argv = ["bridge", "--decision", str(path), "--inst-id", INST, "--symbol", "SOL", "--force-market",
            "--execute", "--confirm-live", "--min-confidence", "60", "--risk-usdt", "2", "--min-risk-pct", ".003",
            "--ct-val", "1", "--lot-sz", ".001", "--tick-sz", ".001", "--max-margin", "200",
            "--max-lever", str(max_lever)]
    if guarded:
        argv += ["--rule-market-max-chase-r", ".3"]
    monkeypatch.setattr(sys, "argv", argv)
    events, records = [], []
    def quote(*args):
        assert args == ("market", "ticker", INST)
        events.append("final-quote")
        return [{"instId": INST, "bidPx": bid, "askPx": ask}]
    def submit(cmd):
        action = cmd[4]
        events.append(action)
        return True
    def exchange_reply(cmd, **kwargs):
        assert cmd[:6] == ["okx", "--profile", "live", "--json", "swap", "place"]
        events.append("place")
        row = {"sCode": "0", "ordId": "O1"} if receipt is None else receipt
        assert f"--slTriggerPx={dec['stop_loss_price']}" in cmd and "--slOrdPx=-1" in cmd
        row = dict({"clOrdId": cmd[cmd.index("--clOrdId") + 1]}, **row)
        return SimpleNamespace(returncode=0, stdout=json.dumps([row]), stderr="")
    monkeypatch.setattr(bridge, "live_price", lambda inst: first)
    monkeypatch.setattr(bridge, "query_rows", quote)
    monkeypatch.setattr(bridge, "run_cmd", submit)
    monkeypatch.setattr(bridge.subprocess, "run", exchange_reply)
    monkeypatch.setattr(bridge, "leverage_ok", lambda *args: events.append("verify-leverage") or True)
    monkeypatch.setattr(bridge, "position_exists", lambda *args: False)
    monkeypatch.setattr(bridge, "record_plan", records.append)
    assert bridge.main() == 0
    return events, records


@pytest.mark.parametrize(("dec","bid","ask","message"), [
    (decision(), 100.29, 100.31, "倍风险"),
    (decision(False), 99.69, 99.71, "倍风险"),
    (decision(tp=101.), 100.05, 100.06, "盈亏比"),
    (decision(stop=99.595, tp=100.547), 100.069, 100.070, "扣成本期望"),
    (decision(stop=99.69, tp=100.6, pullback=True), 99.968, 99.97, "距止损不足"),
    (decision(stop=97.1, tp=106.), 100.19, 100.20, "距止损超过"),
    (decision(False, stop=102.9, tp=94.), 99.80, 99.81, "距止损超过"),
    (decision(pullback=True), 100., 100.02, "触发一侧"),
    (decision(), 99.97, 99.98, "触发一侧"),
    (decision(), 100., None, "报价"),
    (decision(False), None, 100., "报价"),
    (decision(), 100.05, 100., "报价"),
    (decision(), 103., 103.01, "越过"),
])
def test_late_bad_quote_never_places_or_records(monkeypatch, tmp_path, capsys, dec, bid, ask, message):
    events, records = invoke(monkeypatch, tmp_path, dec, bid, ask)
    assert events == ["leverage", "verify-leverage", "final-quote"] and not records
    output = capsys.readouterr().out
    assert message in output and "RULE_MARKET_SUBMITTED=1" not in output


@pytest.mark.parametrize(("dec", "bid", "ask", "price"), [
    (decision(), 100.04, 100.05, 100.05), (decision(False), 99.95, 99.96, 99.95),
    (decision(pullback=True), 99.94, 99.95, 99.95),
    (decision(False, pullback=True), 100.05, 100.06, 100.05),
    (decision(), None, 100.05, 100.05), (decision(False), 99.95, None, 99.95)])
def test_submits_and_sizes_at_final_side(monkeypatch, tmp_path, capsys, dec, bid, ask, price):
    events, records = invoke(monkeypatch, tmp_path, dec, bid, ask)
    assert events == ["leverage", "verify-leverage", "final-quote", "place"]
    assert not records  # An acceptance cannot authorize protection of an aggregate position.
    output = capsys.readouterr().out
    detail = json.loads([line.split("：", 1)[1] for line in output.splitlines() if line.startswith("决策详情：")][-1])
    assert detail["entry_price"] == pytest.approx(price)
    assert 0 < detail["risk_usdt"] <= 2 and detail["sz"] > 0
    assert "RULE_MARKET_SUBMITTED=1" in output and "RULE_MARKET_ORD_ID=O1" in output


def test_leverage_verified_before_quote_cannot_be_overridden(monkeypatch, tmp_path):
    # The new price crosses the 1% stop-width tier and needs lower leverage.
    events, records = invoke(monkeypatch, tmp_path, decision(stop=99.02), 100.08, 100.09, max_lever=50)
    assert events == ["leverage", "verify-leverage", "final-quote"] and not records


@pytest.mark.parametrize("long", [True, False])
@pytest.mark.parametrize(("risk", "chase", "reason"), [
    (1.0, 0.0, None), (1.0, 0.05, None),
    (1.0, 0.2, "扣成本期望"), (0.8, 0.0, "距止损不足 1.00%"),
    (2.5, 0.0, "距止损超过 2.00%"),
])
def test_macro_quote_uses_plan_assumption_through_final_handoff(monkeypatch, tmp_path, capsys,
                                                               long, risk, chase, reason):
    # The stored profile governs the decision even if process defaults change.
    monkeypatch.setenv("PA_ENTRY_PROFILE", "legacy")
    sign = 1 if long else -1
    stop, target, tp2 = 100 - sign * risk, 100 + sign * 2 * risk, 100 + sign * 3 * risk
    quote = 100 + sign * chase * risk
    dec = dict(decision(long, stop=stop, tp=target), take_profit_price_2=tp2,
               entry_profile="macro_trend_3r", estimated_win_rate=39)
    args = (long, 100, stop, target, quote, 0.3)
    # Untagged pending orders keep the previous probability curve and floor (except >2% stop check is macro-only).
    if risk <= 2.0 and chase <= 0.05:
        assert rules.rule_market_quote_rejection(*args) is None
    check = rules.rule_market_quote_rejection(*args, entry_profile=dec["entry_profile"])
    events, _ = invoke(monkeypatch, tmp_path, dec, quote, quote)
    if reason:
        assert reason in check and reason in capsys.readouterr().out
        assert "place" not in events
    else:
        assert check is None and "place" in events


def test_other_market_orders_keep_existing_route(monkeypatch, tmp_path, capsys):
    events, records = invoke(monkeypatch, tmp_path, decision(), None, None, guarded=False, first=100.4)
    assert events == ["leverage", "verify-leverage", "place"]
    assert records[0]["entry_price"] == pytest.approx(100.4)
    assert "RULE_MARKET_SUBMITTED=1" not in capsys.readouterr().out


@pytest.mark.parametrize("receipt", [{"sCode":"51000","ordId":"X"}, {"sCode":"0"}, {"sCode":"0","ordId":"X","clOrdId":"manual"}])
def test_business_error_or_missing_id_never_confirms_submission(monkeypatch, tmp_path, capsys, receipt):
    events, records = invoke(monkeypatch, tmp_path, decision(), 100., 100.01, receipt=receipt)
    assert events == ["leverage", "verify-leverage", "final-quote", "place"] and not records
    assert "RULE_MARKET_SUBMITTED=1" not in capsys.readouterr().out


def test_polled_order_propagates_prices_and_costs(monkeypatch, tmp_path):
    st = {"symbol": "SOL", "inst": INST, "market": "crypto", "side": "long",
          "tier": "确认", "entry": 100., "stop": 99., "tp1": 103., "tp2": 104., "pullback": True,
          "breakout_px": 100.2, "cost_win_pct": .0009, "cost_loss_pct": .0013}
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "trend_state", lambda *_: ("up", .005))
    monkeypatch.setattr(cycle, "_range_reserved_margin", lambda: 0.)
    monkeypatch.setattr(cycle, "_trigger_reserved_margin", lambda: 0.)
    def inspect(sym, dec, path, *args, **kwargs):
        assert kwargs["force_market"] and kwargs["rule_market"]
        sent = json.loads(path.read_text(encoding="utf8"))["stage2_decision"]
        assert (sent["entry_price"], sent["stop_loss_price"], sent["take_profit_price"]) == (100., 99., 103.)
        assert sent["pullback"] and (sent["cost_win_pct"], sent["cost_loss_pct"]) == (.0009, .0013)
        return False
    monkeypatch.setattr(cycle, "guards_and_execute", inspect)
    monkeypatch.setattr(cycle, "positions", lambda *_: pytest.fail("refused quote must not claim any position"))
    assert not cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], st)


def test_exact_limit_and_costs_from_older_pending():
    assert rules.rule_market_quote_rejection(True,100.,99.,103.,100.3,.3) is None
    assert rules.rule_market_quote_rejection(False,100.,101.,97.,99.7,.3) is None
    assert rules.rule_market_quote_rejection(True,100.,99.,103.,float("nan"),.3)


@pytest.mark.parametrize(("route", "receipt", "accepted"), [
    ("poll", "RULE_MARKET_SUBMITTED=1\n", True), ("poll", "最终检查拒绝\n", False),
    ("conditional", "TRIGGER_ALGO_ID=A1\n", True), ("generic_market", "", True)])
def test_scheduler_sets_guard_only_for_rule_market(monkeypatch, tmp_path, route, receipt, accepted):
    from test_r37_risk_sizing import _wire_guards
    calls = _wire_guards(monkeypatch, tmp_path, receipt)
    r = cycle.guards_and_execute(
        cycle.POOL_BY_SYMBOL["SOL"], decision(), tmp_path / "d.json", 10., 10., "币-确认",
        force_market=route != "conditional", trigger_entry=route == "conditional",
        risk_factor=.5, rule_market=route == "poll")
    assert len(calls) == 1 and (bool(r) == accepted)
    cmd = calls[0]
    assert ("--rule-market-max-chase-r" in cmd) == (route == "poll")
    if route == "poll":
        assert float(cmd[cmd.index("--rule-market-max-chase-r") + 1]) == cycle.RULES_MAX_CHASE_R


@pytest.mark.parametrize("old_path", [None, "missing/old.sqlite3"])
def test_relativized_journal_recovers_after_move(tmp_path, monkeypatch, old_path):
    import range_order_intent as intent
    pending = tmp_path / "rules_pending.json"
    db = pending.with_suffix(".market-intents.sqlite3")
    client = intent.prepare(db, prefix="mk")
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", pending)
    assert cycle._reconcile_rule_market(INST, {"market_client_id": client, "market_send_db": old_path})
    assert not intent.begin_send(db, client)


def test_guard_after_claim_checks_manual_replacement_lots(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("real_market_guard", Path(cycle.__file__).with_name("trade_guard.py"))
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    monkeypatch.setattr(guard, "BASE", tmp_path)
    monkeypatch.setattr(guard, "STATE_FILE", tmp_path / "trade_state.json")
    pos = {"posSide": "long", "pos": 2, "cTime": 10010, "avgPx": 100}
    guard.save_state({"plans": {"m": {"instId": INST, "posSide": "long", "market_order_id": "202", "cTime": 10010}}})
    guard.mark_owned(INST, "long", 10010, "market", 2)
    fill = {"instId": INST, "posSide": "long", "side": "buy", "ordId": "202", "ts": "10010", "tag": "CLI"}
    fills = [fill]
    monkeypatch.setattr(guard, "_recent_fills", lambda _: fills)
    assert guard.position_owner(INST, pos) == "system"
    fills.extend([dict(fill, side="sell", ordId="203", ts="10020"), dict(fill, ordId="204", ts="10030", tag="")])
    assert guard.position_owner(INST, pos) == "manual"
    reopened = dict(pos, cTime=10040)
    assert guard.position_owner(INST, reopened) == "unknown"
    fills.append(dict(fill, ordId="205", ts="10040", tag=""))
    assert guard.position_owner(INST, reopened) == "manual"


@pytest.mark.parametrize("lag_ms,expected", [(1, "system"), (5000, "system"), (5001, "unknown")])
def test_guard_after_claim_allows_5000ms_position_ctime_lag(monkeypatch, tmp_path, lag_ms, expected):
    """2026-12-06 ETH 实盘回归：OKX 持仓 cTime 晚于首笔成交 fillTime 1ms~5000ms 时仍须认领为 system。"""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("real_market_guard_lag", Path(cycle.__file__).with_name("trade_guard.py"))
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    monkeypatch.setattr(guard, "BASE", tmp_path)
    monkeypatch.setattr(guard, "STATE_FILE", tmp_path / "trade_state.json")
    ctime = 10010 + lag_ms
    pos = {"posSide": "long", "pos": 2, "cTime": ctime, "avgPx": 100}
    guard.save_state({"plans": {"m": {"instId": INST, "posSide": "long", "market_order_id": "202", "cTime": ctime}}})
    guard.mark_owned(INST, "long", ctime, "market", 2)
    fills = [{"instId": INST, "posSide": "long", "side": "buy", "ordId": "202", "ts": "10010", "tag": "CLI"}]
    monkeypatch.setattr(guard, "_recent_fills", lambda _: fills)
    assert guard.position_owner(INST, pos) == expected
