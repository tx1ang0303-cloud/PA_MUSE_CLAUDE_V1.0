"""SOXL protection round trips with an in-memory venue."""
import pytest
from test_r32_staged_exits import FakeEx, _wire, tg  # noqa: F401
from test_r33_manual_guard import INST, POS, MANUAL_FILL

KEY = INST + "|long"


@pytest.fixture
def case(monkeypatch, tg):
    ex = FakeEx(positions=[dict(POS,instId=INST)],fills=[MANUAL_FILL],price=100.5)
    _wire(monkeypatch,tg,ex)
    monkeypatch.setattr(tg,"_manual_terminal",lambda *a,**k:False)
    logs=[]
    return ex,lambda:tg.protect_manual_positions(INST,logs.append,.01),logs


def test_place_sent_once_across_lost_ack_restart(monkeypatch,tg,case):
    ex,run,logs=case
    pending=[]
    orig=ex.okx_json
    def lost(*args,**kw):
        v=orig(*args,**kw)
        if args[:3]==("swap","algo","place"):
            pending.append(ex.algos.pop())
            return None
        return v
    monkeypatch.setattr(tg,"_okx_json",lost)
    assert not run() and not run()
    assert tg.manual_protection_pending(INST)
    assert len(ex.placed)==1
    assert "ALERT" in logs[-1]
    ex.algos.extend(pending)
    assert run() and len(ex.placed)==1 and not tg.manual_protection_pending(INST)


@pytest.mark.parametrize("field,bad",[("instId","BTC-USDT-SWAP"),("posSide","short"),("side","buy"),
                                      ("sz","1"),("slTriggerPx","85"),("slOrdPx","90"),
                                      ("state","effective"),("algoClOrdId","other"),("slTriggerPxType","mark"), ("tdMode","isolated")])
def test_no_success_from_wrong_readback(monkeypatch,tg,case,field,bad):
    ex,run,logs=case
    old=ex.run_cmd
    def place(args):
        old(args)
        ex.algos[-1][field]=bad
        return True
    monkeypatch.setattr(ex,"run_cmd",place)
    assert not run()
    assert "px" not in tg.load_state()["manual_guard"][KEY]
    assert tg.manual_protection_pending(INST)


@pytest.mark.parametrize("what",["size","price","timeout"])
def test_amend_does_not_record_unconfirmed_target(monkeypatch,tg,case,what):
    ex,run,_=case
    assert run()
    prev=tg.load_state()["manual_guard"][KEY]
    if what=="size":
        ex.positions[0]["pos"]="4"
    else:
        ex.price=103
    def failed(*args,**kw):
        if what=="timeout":raise TimeoutError
        return True,""
    monkeypatch.setattr(tg,"_okx",failed)
    assert not run()
    rec=tg.load_state()["manual_guard"][KEY]
    assert (rec["px"],rec["confirmed_qty"])==(prev["px"],prev["confirmed_qty"])
    assert tg.manual_protection_pending(INST)
    monkeypatch.setattr(tg,"_okx",ex.okx)
    assert run() and not tg.manual_protection_pending(INST)
    assert len(ex.placed)==1


def test_user_order_not_modified_even_if_same_price(monkeypatch,tg,case):
    ex,run,_=case
    assert run()
    a=ex.algos[0]
    a["algoClOrdId"]="user"
    a["tag"]=""
    assert not run() and not ex.calls


def test_no_double_after_active_lookup_timeout(monkeypatch,tg,case):
    ex,run,_=case
    old=tg.active_algos
    monkeypatch.setattr(tg,"active_algos",lambda inst:None if ex.placed else [])
    assert not run() and not run()
    monkeypatch.setattr(tg,"active_algos",old)
    assert run() and len(ex.placed)==1


def test_bad_state_blocks_submit(tg,case):
    ex,run,_=case
    tg.STATE_FILE.write_text("{")
    assert tg.manual_protection_pending(INST)
    try:
        assert not run()
    except ValueError:
        pass
    assert not ex.placed


def test_order_specific_refusal_can_retry(monkeypatch,tg,case):
    ex,run,logs=case
    old=ex.okx_json
    def reject(*a,**k):
        if a[:3]==("swap","algo","place"):
            return [{"algoClOrdId":a[-1],"sCode":"51121","algoId":""}]
        return old(*a,**k)
    monkeypatch.setattr(tg,"_okx_json",reject)
    assert not run() and tg.manual_protection_pending(INST)
    monkeypatch.setattr(tg,"_okx_json",old)
    assert run() and len(ex.placed)==1

@pytest.mark.parametrize("field,bad",[("pos","NaN"),("pos",None),("pos","-1"),("instId","wrong")])
def test_malformed_position_never_means_flat(tg,case,field,bad):
    ex,run,_=case
    assert run()
    ex.positions[0][field]=bad
    assert not run()
    assert tg.load_state()["manual_guard"].get(KEY)
    assert not ex.calls


def test_full_fraction_user_order_can_cover_without_sz(tg,case):
    ex,run,_=case
    ex.algos.append({"instId":INST,"posSide":"long","side":"sell","slTriggerPx":"99",
                     "slTriggerPxType":"last","slOrdPx":"-1","ordType":"conditional",
                     "algoId":"u","state":"live","tdMode":"cross","tag":"","closeFraction":"1"})
    assert run()
    assert not ex.placed and not ex.calls


def test_detail_terminal_requires_order_identity(monkeypatch,tg):
    import auto_trade_cycle as cycle
    r={"instId":INST,"posSide":"long","side":"sell","state":"canceled","ordType":"conditional",
       "algoId":"123","algoClOrdId":"cid"}
    rec={"manual_client_id":"cid"}
    monkeypatch.setattr(cycle,"_trigger_algo_detail",lambda client_id:{"code":"0","data":[r]})
    assert tg._manual_terminal("long",rec)
    r["algoClOrdId"]="wrong"
    assert not tg._manual_terminal("long",rec)
    r.update(algoClOrdId="cid",state="effective")
    assert not tg._manual_terminal("long",rec)
    assert tg._manual_terminal("long",rec,flat=True)
