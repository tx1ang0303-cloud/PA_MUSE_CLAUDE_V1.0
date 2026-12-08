"""Opt-in range entry profile. All account reads, receipts and orders in this suite are local fakes."""
from datetime import datetime, timezone
import json
import sys
from types import SimpleNamespace

import pytest
import auto_trade_cycle as cycle
from test_r30_range import INST, PLAN_L, _res, rsb, placer


def unexpected(*args, **kwargs):
    pytest.fail(f"unexpected trading or network action: {args!r}")


def result():
    plan = dict(PLAN_L, range_tier="edge", entry_profile="range_net_rr",
                take_profit_price=38.35, cost_win_pct=.0005, cost_loss_pct=.0009)
    res = _res(plans={"long": [plan]})
    res["range"].update(mode="structure", status="confirmed", structure_id="same")
    return res


@pytest.fixture
def enabled(rsb, monkeypatch):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "range_net_rr")
    return rsb


@pytest.mark.parametrize("source,breaker,expected", [
    ("rules", "ok", ["stocks", "crypto"]), ("rules", "unknown", []),
    ("off", "ok", []), ("llm", "ok", []),
])
def test_main_keeps_existing_protection_and_respects_source(enabled, monkeypatch, source, breaker, expected):
    events = []
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", source)
    monkeypatch.setattr(cycle, "RANGE_CRYPTO_ENABLED", True)
    monkeypatch.setattr(cycle, "STOCK_CLOSED_TREND_ENABLED", True)
    monkeypatch.setattr(cycle, "range_entries_allowed", lambda: True)
    monkeypatch.setattr(cycle, "ensure_okx_cli", lambda: True)
    monkeypatch.setattr(cycle, "active_modes", lambda: ["stocks", "crypto"])
    held = cycle.POOL_BY_SYMBOL["BTC"]
    monkeypatch.setattr(cycle, "get_selection", lambda *a: [held])
    monkeypatch.setattr(cycle, "live_pool_insts", lambda: {held["inst"]})
    monkeypatch.setattr(cycle, "manual_busy_insts", lambda: set())
    monkeypatch.setattr(cycle, "datetime", SimpleNamespace(now=lambda _: datetime(2026,12,2,18,1,tzinfo=timezone.utc)))
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2))
    for name in ("refresh_universe", "refresh_quota", "_retire_ineligible_pending", "mark_trigger_fills",
                 "manage_range_orders", "range_order_ids", "flat_stocks_before_close", "cancel_due_closed_triggers",
                 "flatten_closed_stock_trend", "_observe_stock_ranges_if_due", "process_rule_triggers"):
        monkeypatch.setattr(cycle, name, lambda *a, n=name, **kw: events.append(n))
    for name in ("cancel_stale_orders","reconcile_algos","protect_profits","close_stale_positions",
                 "attach_missing_oco","protect_manual_positions"):
        monkeypatch.setattr(cycle.trade_guard, name, lambda *a, n=name, **kw: events.append(n))
    monkeypatch.setattr(cycle.trade_guard, "breaker_status", lambda *a: events.append("breaker") or breaker)
    for name in ("run_rules_shadow", "run_closed_stock_trend", "register_rule_setups"):
        monkeypatch.setattr(cycle, name, unexpected)
    monkeypatch.setattr(cycle, "run_range_rules", lambda market, **kw: [market])
    out=[]
    monkeypatch.setattr(cycle, "register_range_setups", out.extend)
    assert cycle.main() == 0 and out == expected
    assert events.index("_retire_ineligible_pending") < events.index("mark_trigger_fills") < events.index("reconcile_algos")
    assert events.index("protect_profits") < events.index("breaker")
    assert "attach_missing_oco" in events and "flatten_closed_stock_trend" in events


@pytest.mark.parametrize("removed", ["_retire_ineligible_pending","process_rule_triggers","register_rule_setups"])
def test_all_trend_entry_points_retire_and_reconcile(enabled, monkeypatch, removed):
    # Ordinary poll, possibly submitted conditional, identified conditional and submitted market.
    book = {
        "BTC-USDT-SWAP":{"symbol":"BTC","system":"crypto","side":"long","tier":"确认","margin":12},
        "ETH-USDT-SWAP":{"symbol":"ETH","system":"crypto15","side":"short","trigger_client_id":"t1","margin":14},
        "MSTR-USDT-SWAP":{"symbol":"MSTR","system":"stocks1h","side":"long","algo_id":"a1","margin":16},
        "SOXL-USDT-SWAP":{"symbol":"SOXL","system":"stocks","side":"short","market_client_id":"m1","margin":18}}
    cycle._save_pending(book)
    monkeypatch.setattr(cycle, "execute_rule_setup", unexpected)
    monkeypatch.setattr(cycle, "place_rule_trigger", unexpected)
    monkeypatch.setattr(cycle.trade_guard, "live_price", unexpected)
    calls = []
    monkeypatch.setattr(cycle, "run", lambda cmd, **kw: calls.append(cmd[-1]) or SimpleNamespace(returncode=1,stdout=""))
    monkeypatch.setattr(cycle, "_recover_trigger_submission", lambda *a: "unknown")
    monkeypatch.setattr(cycle, "_reconcile_trigger", lambda *a: calls.append("child") or False)
    terminal = False
    monkeypatch.setattr(cycle, "_reconcile_rule_market", lambda *a: calls.append("market") or terminal)
    handler = getattr(cycle, removed)
    args = ([{"symbol":"BTC","system":"crypto","outcome":"trade","plan":{"tier":"确认"}}],) if removed=="register_rule_setups" else ()
    handler(*args)
    pending = cycle._load_pending()
    assert set(pending)==set(book)-{"BTC-USDT-SWAP"} and cycle._trigger_reserved_margin()==48
    assert {"a1","child","market"} <= set(calls)
    terminal=True
    handler(*args)
    assert "SOXL-USDT-SWAP" not in cycle._load_pending() and cycle._trigger_reserved_margin()==30


def test_direct_trend_and_legacy_paths_cannot_execute_or_reverse(enabled, monkeypatch):
    s = cycle.POOL_BY_SYMBOL["BTC"]
    for name in ("run", "positions", "trend_state", "_load_range"):
        monkeypatch.setattr(cycle, name, unexpected)
    monkeypatch.setattr(cycle.trade_guard, "close_position_market", unexpected)
    assert not hasattr(cycle, "trade_one")
    assert not cycle.execute_rule_setup(s,{})
    assert cycle.place_rule_trigger(s,{}) == (None,0)
    assert cycle.guards_and_execute(s,{},None,1,1,"legacy",force_market=True) is None
    # Passing the range dispatch flag with a trend decision cannot authorize the bridge.
    assert cycle.guards_and_execute(s,{},None,1,1,"legacy",range_entry=True) is None


@pytest.mark.parametrize("flaw",["fee_failure","no_marker","no_structure","unconfirmed","fixed"])
def test_replayed_invalid_range_cannot_reach_quota_or_placement(enabled, monkeypatch, placer, flaw):
    res=result()
    plan=res["plans"]["long"][0]
    if flaw=="fee_failure":
        plan["take_profit_price"]=plan["entry_price"]+.02
    elif flaw=="no_marker":
        plan.pop("entry_profile")
    elif flaw=="no_structure":
        res["range"].pop("structure_id")
    elif flaw=="unconfirmed":
        res["range"]["status"]="suspended"
    else:
        res["range"]["mode"]="fixed60"
    monkeypatch.setattr(cycle, "_preempt_quota_for", unexpected)
    assert not cycle.register_range_setups([res]) and not placer["placed"]


def test_confirmed_plan_reconciles_old_order_then_retains_new_receipt_on_restart(enabled, monkeypatch, placer):
    res=result()
    old=dict(ord_id="old",structure_id="same",tier="edge",px=PLAN_L["entry_price"],margin=25,placed=10)
    cycle._save_range({INST:dict(symbol="SOXL", inst=INST, orders={"long":[old]},filled={})})
    state="live"
    monkeypatch.setattr(cycle, "_order_detail", lambda inst, oid: {"state":state,"ordId":oid,"accFillSz":"0"})
    cycle.register_range_setups([res], now=30)
    assert not placer["placed"] and cycle._range_reserved_margin()==25
    assert cycle._load_range()[INST]["orders"]["long"][0]["retiring_structure"]
    state="canceled"
    cycle.register_range_setups([res],now=35)
    record=cycle._load_range()[INST]["orders"]["long"][0]
    assert record["entry_profile"]=="range_net_rr" and record["structure_id"]=="same" and record["ord_id"]=="O1"
    cycle.register_range_setups([res],now=40)
    assert len(placer["placed"])==1 and {e[1] for e in placer["cancelled"]}=={"old"}


def test_forced_structure_reaches_subprocess_and_terminal_reconciliation(rsb,monkeypatch):
    monkeypatch.setenv("PA_RANGE_MODE","fixed60")
    calls=[]
    def run(cmd,**kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=1,stdout="",stderr="")
    monkeypatch.setattr(cycle,"run",run)
    monkeypatch.delenv("PA_ENTRY_PROFILE",raising=False)
    monkeypatch.setenv("PA_STOCKS_ENABLED","true")
    cycle.run_range_rules("crypto",record=False)
    assert not cycle._structure_range_enabled() and "--range-mode" not in calls[-1]
    assert cycle._entry_block_reason(INST) is None
    monkeypatch.setenv("PA_ENTRY_PROFILE"," RANGE_NET_RR ")
    cycle.run_range_rules("crypto",record=False)
    assert cycle._needs_structure_reconciliation({}) and calls[-1][calls[-1].index("--range-mode")+1]=="structure"


def test_profile_and_costs_reach_final_bridge_file(enabled):
    p=dict(result()["plans"]["long"][0],structure_id="same")
    dec,path=cycle._range_decision_file(cycle.POOL_BY_SYMBOL["SOXL"],p)
    assert json.loads(path.read_text(encoding="utf8"))["stage2_decision"]==dec
    assert all(p[k]==dec[k] for k in ["entry_profile","structure_id","cost_win_pct","cost_loss_pct"])


def test_filled_side_loses_unqualified_addon_but_held_protection_and_other_side_remain(enabled,monkeypatch,placer):
    r=result()
    cycle.register_range_setups([r],now=30)
    st=cycle._load_range()
    fill={"ord_id":"filled-original","at":10,"cTime":8000,"sl":34,"tp1":48,"structure_id":"same"}
    st[INST]["filled"]["long"]=fill
    cycle._save_range(st)
    monkeypatch.setattr(cycle,"_maybe_release_runner",lambda *args: None)
    short=dict(r["plans"]["long"][0],order_direction="做空",entry_price=100,stop_loss_price=101,take_profit_price=97)
    r["plans"]={"short":[short]}
    cycle.register_range_setups([r],now=35)
    saved=cycle._load_range()[INST]
    assert "long" not in saved["orders"] and saved["filled"]=={"long":fill}
    assert saved["orders"]["short"][0]["entry_profile"]=="range_net_rr"
    assert [a[1] for a in placer["cancelled"]]==["O1"]


@pytest.mark.parametrize("route", ["cancel","sync"])
@pytest.mark.parametrize("pos_size,verdict", [(20,"mixed"),(1.01,"mixed"),(1,"owned")])
def test_missing_sibling_receipt_preserves_reservation_before_ownership(enabled, monkeypatch, route, pos_size, verdict):
    first={"ord_id":"a","placed":10,"margin":22,"px":38,"sl":37,"tier":"inner"}
    other=dict(first,ord_id="b",tier="edge")
    st={"orders":{"long":[first,other]},"filled":{}}
    q={"posSide":"long","pos":pos_size,"cTime":12100}
    rows={"a":{"ordId":"a","state":"canceled","accFillSz":"1","fillTime":"12100"},"b":None}
    monkeypatch.setattr(cycle,"positions",lambda inst:[q])
    monkeypatch.setattr(cycle.trade_guard,"open_orders",lambda inst:[])
    monkeypatch.setattr(cycle,"_order_detail",lambda inst,oid:rows[oid])
    monkeypatch.setattr(cycle,"_cancel_range_order",lambda *a:True)
    seen=[]
    monkeypatch.setattr(cycle,"_mark_owned",lambda *a:seen.append("owned") or True)
    monkeypatch.setattr(cycle,"_mark_mixed",lambda *a:seen.append("mixed") or True)
    def run():
        if route=="cancel":
            return cycle._drop_range_order(INST,st,"long",first,"旧单退出",20)
        return cycle._sync_range(INST,st,20)
    for _ in range(4):
        run()
        assert not seen and not st["filled"] and cycle._range_reserved_margin({INST:st})==44
    rows["b"]={"ordId":"b","state":"canceled","accFillSz":"0"}
    run()
    assert set(seen)=={verdict}
    assert bool(st["filled"])==(verdict=="owned")


def test_manual_busy_blocks_verified_range_signal(enabled,monkeypatch,placer):
    monkeypatch.setattr(cycle,"MANUAL_BUSY",{INST})
    assert not cycle.register_range_setups([result()]) and not placer["placed"]
