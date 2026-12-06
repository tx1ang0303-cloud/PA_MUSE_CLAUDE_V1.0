"""SOXL protection failures block new risk. All venue calls are mocked."""
import pytest
import auto_trade_cycle as c
from test_r32_staged_exits import tg  # noqa: F401

SOXL = "SOXL-USDT-SWAP"
NVDA = "NVDA-USDT-SWAP"
SYM = dict(inst=SOXL, symbol="SOXL", tick_sz=.01, lot_sz=1, ct_val=1)


def broken(*a, **kw):
    raise OSError("unavailable")


@pytest.fixture(autouse=True)
def context(monkeypatch):
    monkeypatch.setattr(c, "SIGNAL_SOURCE", "rules")
    monkeypatch.setattr(c, "log", lambda *_: None)
    monkeypatch.setattr(c, "_soxl_guard_failed", False)
    monkeypatch.setattr(c.trade_guard, "manual_protection_pending", lambda inst: False)


@pytest.mark.parametrize("check", [lambda *_:False, lambda *_:None, broken])
def test_cycle_blocks_until_next_check_without_affecting_other_instruments(monkeypatch,check):
    with c._track_trigger_withdrawals():
        monkeypatch.setattr(c.trade_guard,"protect_manual_positions",check)
        c._check_manual_protection(SYM)
        assert c._entry_block_reason(SOXL)
        assert c._soxl_final_block(SOXL) == "manual_protection_pending"
        assert c._soxl_final_block(NVDA) is None
    with c._track_trigger_withdrawals():
        monkeypatch.setattr(c.trade_guard,"protect_manual_positions",lambda *_:True)
        c._check_manual_protection(SYM)
        assert c._soxl_protection_block(SOXL) is None


def test_malformed_or_unconfirmed_real_state_blocks_new_entry(tg,monkeypatch):
    monkeypatch.setattr(c.trade_guard,"manual_protection_pending",tg.manual_protection_pending)
    tg.STATE_FILE.write_text("{",encoding="utf8")
    assert c._entry_block_reason(SOXL)
    tg.save_state({"manual_guard":{SOXL+"|long":{"confirmed":False}}})
    assert c._entry_block_reason(SOXL)
    tg.save_state({"manual_guard":{SOXL+"|long":{"confirmed":True}}})
    assert not c._soxl_protection_block(SOXL)
    monkeypatch.setattr(c.trade_guard,"manual_protection_pending",broken)
    assert c._entry_block_reason(SOXL) and c._soxl_protection_block(NVDA) is None


@pytest.mark.parametrize("state", [None,{},[{"posSide":"long","pos":1}],[{"posSide":"short","pos":1}]])
def test_final_query_needs_positive_evidence_of_flat(monkeypatch,state):
    monkeypatch.setattr(c.trade_guard,"open_positions",lambda _:state)
    assert c._soxl_final_block(SOXL)


def test_position_opened_during_preflight_prevents_bridge_submission(monkeypatch,tmp_path):
    monkeypatch.setattr(c,"positions",lambda _: [])
    monkeypatch.setattr(c.trade_guard,"open_orders",lambda _: [])
    monkeypatch.setattr(c,"all_positions",lambda: [])
    monkeypatch.setattr(c,"usdt_avail",lambda: 500)
    monkeypatch.setattr(c,"trend_state",lambda _: ('neutral',0))
    monkeypatch.setattr(c,"atr_pct",lambda _: .01)
    monkeypatch.setattr(c.trade_guard,"open_positions",lambda _:[{"posSide":"short","pos":10}])
    monkeypatch.setattr(c,"run",lambda *a,**kw:pytest.fail("unexpected order"))
    result=c.guards_and_execute(SYM,dict(order_direction="long",entry_price=42,stop_loss_price=41),
                                tmp_path/"dec.json",1,1,"确认")
    assert result is False


def test_withdraw_only_soxl_entry_and_keep_uncertain_terminal_receipt(monkeypatch):
    pend={SOXL:{"algo_id":"s"},NVDA:{"algo_id":"n"}}
    cancelled=[]
    monkeypatch.setattr(c,"_load_pending",lambda:pend)
    monkeypatch.setattr(c,"_save_pending",lambda _:None)
    monkeypatch.setattr(c,"_cancel_trigger",lambda inst,*args:cancelled.append(inst) or False)
    monkeypatch.setattr(c.trade_guard,"manual_protection_pending",lambda _:True)
    c._retire_ineligible_pending(only_inst=SOXL)
    assert cancelled == [SOXL] and SOXL in pend and pend[NVDA]=={"algo_id":"n"}


def test_contract_multiplier_is_forwarded_only_for_soxl(monkeypatch):
    args=[]
    monkeypatch.setattr(c.trade_guard,"protect_manual_positions",lambda *a:args.append(a) or True)
    c._check_manual_protection(dict(SYM, ct_val=.5))
    c._check_manual_protection(dict(SYM, inst=NVDA, ct_val=.2))
    assert args[0]==(SOXL,c.log,.01,.5) and args[1]==(NVDA,c.log,.01)


def test_failure_withdraws_range_entries_without_flattening_held(monkeypatch):
    order={"ord_id":"pending"}
    position={"long":{"qty":5}}
    pair={SOXL:{"orders":{"long":[order]},"filled":position},NVDA:{"untouched":True}}
    calls=[]
    monkeypatch.setattr(c,"_load_range",lambda:pair)
    monkeypatch.setattr(c,"_save_range",lambda v:None)
    monkeypatch.setattr(c,"_retire_ineligible_pending",broken)
    monkeypatch.setattr(c,"_drop_side_orders",lambda inst,*a:calls.append(inst))
    monkeypatch.setattr(c,"_soxl_guard_failed",True)
    c._retire_unprotected_soxl_entries()
    assert calls==[SOXL] and pair[SOXL]["filled"]=={"long":{"qty":5}}
    assert order["retiring_entry"] and pair[NVDA]=={"untouched":True}
