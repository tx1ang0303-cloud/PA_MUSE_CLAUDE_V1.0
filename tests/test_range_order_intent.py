"""Crash boundaries, local corruption, and closed-loop range ownership. All venue calls are fakes."""
import json
import importlib.util
from pathlib import Path

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge
import range_order_intent as intent
guard_spec = importlib.util.spec_from_file_location("intent_guard_real", Path(cycle.__file__).with_name("trade_guard.py"))
trade_guard = importlib.util.module_from_spec(guard_spec)
guard_spec.loader.exec_module(trade_guard)


def test_bridge_send_fence_confirms_exact_id_only(tmp_path):
    db = tmp_path / "fence.sqlite"
    cid = intent.prepare(db)
    sent = []
    details = {"side": "buy", "posSide": "long", "sz": 1, "entry_price": 99, "stop_loss_price": 90,
               "range_client_id": cid, "range_intent_db": str(db)}
    def send(command):
        sent.append(command)
        return json.dumps([{"clOrdId": cid, "ordId": "123", "sCode": "0"}])
    assert bridge.place_range_entry("BTC-USDT-SWAP", details, run=send) == "123"
    assert intent.recover(db, cid) == ("accepted", "123")
    assert bridge.place_range_entry("BTC-USDT-SWAP", details, run=send) is None
    assert len(sent) == 1 and sent[0][-2:] == ["--clOrdId", cid]
    assert len(cid) == 32 and cid.isalnum()
    assert intent.confirmed_order_id('[{"ordId":"123","clOrdId":"other","sCode":"0"}]', cid) is None


def test_unsent_child_is_fenced_and_unknown_requires_evidence(tmp_path):
    db = tmp_path / "f.sqlite"
    cid = intent.prepare(db)
    assert intent.recover(db, cid) == ("aborted", None)
    assert not intent.begin_send(db, cid)
    cid = intent.prepare(db)
    assert intent.begin_send(db, cid)
    assert not intent.definite_rejection('{"code":"50004"}', cid)
    assert not intent.definite_rejection(json.dumps([{"clOrdId":"other","sCode":"51008"}]), cid)
    assert intent.definite_rejection(json.dumps([{"clOrdId":cid,"sCode":"51008"}]), cid)
    assert intent.recover(db, cid) == ("sending", None)
    with pytest.raises(ValueError):
        intent.reviewed_absence(db, cid, "")
    intent.reviewed_absence(db, cid, "venue inquiry: no order or fill")
    assert intent.recover(db, cid) == ("rejected", None)


def test_crash_after_venue_send_preserves_reservation_and_recovers(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "LOG", tmp_path / "log")
    sym = cycle.POOL_BY_SYMBOL["SOXL"]
    inst = sym["inst"]
    sf = tmp_path/"range_state.json"
    monkeypatch.setattr(cycle,"RANGE_STATE_FILE",sf)
    state = {inst:{"symbol":"SOXL","inst":inst,"orders":{},"filled":{}}}
    q = {"range_tier":"inner","entry_price":50,"take_profit_price":52,"stop_loss_price":49,
         "order_direction":"做多","expectancy_r":0.25}
    calls=[]
    def crash(sym,plan,reserved,weight):
        row=json.loads(sf.read_text(encoding="utf-8"))[inst]["orders"]["long"][0]
        cid=plan["range_client_id"]
        assert row["client_id"]==cid and row["margin"]>0 and row["risk"]>0
        assert intent.begin_send(cycle._range_intent_db(),cid)
        calls.append(cid)
        raise TimeoutError("the fake venue accepted but the parent's reply was lost")
    monkeypatch.setattr(cycle,"place_range_order",crash)
    monkeypatch.setattr(cycle,"okx_json",lambda *args:{})
    monkeypatch.setattr(cycle,"_trigger_reserved_margin",lambda:0)
    monkeypatch.setattr(cycle.trade_guard,"open_orders",lambda inst:[])
    monkeypatch.setattr(cycle,"positions",lambda inst:[])
    def place(book):
        cycle._place_range_sides(sym,book[inst],{"long":[q]},{"height":2,"structure_id":"box"},book,1000)
    place(state)
    recovered=cycle._load_range()
    place(recovered)
    assert len(calls)==1 and cycle._range_reserved_margin(recovered)>0
    hold=recovered[inst]["orders"]["long"][0]
    assert cycle._drop_range_order(inst,recovered[inst],"long",hold,"retire",1100) is False
    assert cycle.range_order_ids(inst)=={"client:"+calls[0]}
    live={"instId":inst,"clOrdId":calls[0],"ordId":"42","state":"live","accFillSz":"0","posSide":"long"}
    monkeypatch.setattr(cycle.trade_guard,"open_orders",lambda inst:[live])
    cycle._sync_range(inst,recovered[inst],1200)
    assert recovered[inst]["orders"]["long"][0]["ord_id"]=="42"
    assert intent.recover(cycle._range_intent_db(),calls[0])==("accepted","42")


def test_corrupt_main_preserves_file_and_only_protects_recorded_risk(monkeypatch,tmp_path):
    monkeypatch.setattr(cycle, "LOG", tmp_path / "log")
    monkeypatch.setattr(trade_guard,"BASE",tmp_path)
    path=tmp_path/"range_state.json"
    monkeypatch.setattr(cycle,"RANGE_STATE_FILE",path)
    inst="SOXL-USDT-SWAP"
    known={inst:{"orders":{"long":[{"ord_id":"77","margin":9}]},"filled":{}}}
    assert cycle._save_range(known)
    path.write_text("{broken",encoding="utf-8")
    state=cycle._load_range()
    assert isinstance(state,cycle._DegradedRangeState) and state[inst]["orders"]["long"][0]["ord_id"]=="77"
    assert isinstance(cycle.register_range_setups([{"symbol":"SOXL","outcome":"trade","plans":{"long":[{}]}}]),cycle._DegradedRangeState)
    assert cycle._save_range(state) and path.read_text(encoding="utf-8")=="{broken"
    assert trade_guard._range_unresolved(inst,"long") is True
    assert trade_guard._range_unresolved(inst,"short") is None
    p={"posSide":"short","cTime":"123456","pos":"1","openAvgPx":"50"}
    monkeypatch.setattr(trade_guard,"load_state",lambda:{"owned":{inst+"|short":{"cTime":123456,"sz":1}}})
    assert trade_guard.position_owner(inst,p)=="system"
    assert trade_guard.position_owner(inst,{**p,"cTime":"123457"})=="unknown"
    assert "__range_snapshot_unavailable__" in cycle.range_order_ids(inst)
    monkeypatch.setattr(trade_guard,"live_price",lambda inst:50)
    monkeypatch.setattr(trade_guard,"open_orders",lambda inst:[{"ordId":"888","clOrdId":"abc","ordType":"post_only","px":"10","cTime":"1","posSide":"short","side":"sell"}])
    assert trade_guard.cancel_stale_orders(inst,lambda *_:None,keep_ids={"client:abc"})==[]
    assert trade_guard.cancel_stale_orders(inst,lambda *_:None,keep_ids=cycle.range_order_ids(inst))==[]

def test_main_write_failure_never_reaches_venue(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "RANGE_STATE_FILE", tmp_path / "range_state.json")
    monkeypatch.setattr(cycle, "LOG", tmp_path / "log")
    sym = cycle.POOL_BY_SYMBOL["SOXL"]
    state = {sym["inst"]: {"symbol": "SOXL", "orders": {}, "filled": {}}}
    assert cycle._save_range(state)
    original = cycle.RANGE_STATE_FILE.read_bytes()
    attempted = []
    monkeypatch.setattr(cycle, "_save_range", lambda state: False)
    monkeypatch.setattr(cycle, "_trigger_reserved_margin", lambda: 0)
    monkeypatch.setattr(cycle, "place_range_order", lambda *args: attempted.append(args))
    plan = {"range_tier": "inner", "entry_price": 50, "stop_loss_price": 49, "take_profit_price": 51}
    cycle._place_range_sides(sym, state[sym["inst"]], {"long": [plan]}, {"height": 2}, state, 1000)
    assert not attempted and not state[sym["inst"]]["orders"]
    assert cycle.RANGE_STATE_FILE.read_bytes() == original
