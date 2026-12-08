"""顺势条件单的终态、子单归属、撤单和防护交接；所有交易所读写均由本地假接口替代。"""
import base64
import hashlib
import hmac
import http.client
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import auto_trade_cycle as cycle


INST = "SOL-USDT-SWAP"
READ_DETAIL = cycle._trigger_algo_detail  # 仅下面假配置、假 HTTPS 的测试使用
READ_PARENT = cycle._trigger_algo_row


def fill(oid, qty, when, trade_id, side="buy"):
    return {"instId": INST, "ordId": oid, "tradeId": trade_id, "posSide": "long",
            "side": side, "fillSz": str(qty), "fillTime": str(when), "tag": ""}


@pytest.fixture
def env(monkeypatch, tmp_path):
    gspec = importlib.util.spec_from_file_location("guard_trigger_handoff", Path(cycle.__file__).with_name("trade_guard.py"))
    guard = importlib.util.module_from_spec(gspec)
    gspec.loader.exec_module(guard)
    monkeypatch.setattr(guard, "BASE", tmp_path)
    monkeypatch.setattr(guard, "STATE_FILE", tmp_path / "trade_state.json")
    monkeypatch.setattr(cycle, "trade_guard", guard)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "log")
    st = {"algo_id": "A", "created": 10, "side": "long", "symbol": "SOL", "expires": 1e8, "margin": 42}
    parent = {"instId": INST, "algoId": "A", "ordType": "trigger", "posSide": "long", "state": "effective", "ordId": "C"}
    order = {"instId": INST, "algoId": "A", "ordId": "C", "posSide": "long", "side": "buy", "state": "filled",
             "accFillSz": "3", "cTime": "10010", "fillTime": "10012"}
    pos = {"posSide": "long", "pos": 3, "cTime": 10012, "avgPx": 100}
    d = SimpleNamespace(guard=guard, st=st, parent=parent, orders=[order], pos=[pos], hist=[],
                        fills=[fill("C", 3, 10012, "own-c")], log=[])
    cycle._save_pending({INST: st})
    monkeypatch.setattr(cycle, "_trigger_algo_row", lambda inst, aid: d.parent)
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: set())
    def read(*args):
        if args[:2] == ("swap", "get"):
            return [r for r in d.orders if r.get("ordId") == args[-1]]
        if args[:2] == ("account", "positions-history"):
            return d.hist
        if args[:2] == ("swap", "fills"):
            if "--ordId" in args:
                return [r for r in d.fills if r.get("ordId") == args[-1]]
            return d.fills
        pytest.fail(f"unexpected read {args}")
    monkeypatch.setattr(cycle, "okx_json", read)
    monkeypatch.setattr(cycle, "positions", lambda inst: d.pos)
    monkeypatch.setattr(cycle, "MANUAL_BUSY", set())
    monkeypatch.setattr(guard, "_recent_fills", lambda inst: d.fills)
    return d


@pytest.mark.parametrize("problem", ["missing_parent", "no_child", "wrong_child", "opposite", "reduce",
                                     "no_size", "no_time", "wrong_algo", "unknown_positions", "invisible"])
def test_unknown_keeps_record_and_margin_without_claim(env, problem):
    child = env.orders[0]
    if problem == "missing_parent":
        env.parent = None
    elif problem == "no_child":
        env.parent.pop("ordId")
    elif problem == "wrong_child":
        child["ordId"] = "other"
    elif problem == "opposite":
        child["side"] = "sell"
    elif problem == "reduce":
        child["reduceOnly"] = True
    elif problem == "no_size":
        child.pop("accFillSz")
    elif problem == "no_time":
        child.pop("fillTime")
    elif problem == "wrong_algo":
        child["algoId"] = "foreign"
    elif problem == "unknown_positions":
        env.pos = None
    else:
        env.pos = []
    cycle.mark_trigger_fills()
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42
    assert not env.guard.load_state().get("owned")
    assert "保留记录和预留额度" in cycle.LOG.read_text(encoding="utf8")


def test_partial_and_reduced_without_legacy_plan_size(env):
    env.orders[0].update(state="partially_filled", accFillSz="2")
    env.fills = [fill("C", 2, 10012, "own-c")]
    env.pos[0]["pos"] = 2
    cycle.mark_trigger_fills()
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42
    assert env.guard.position_owner(INST, env.pos[0]) == "system"
    env.orders[0].update(state="canceled")
    env.pos[0]["pos"] = 1
    env.fills.append(fill("stop", 1, 10013, "close-1", "sell"))
    cycle.process_rule_triggers(now=35)
    assert cycle._load_pending() == {}
    assert env.guard.load_state()["owned"][INST + "|long"]["sz"] == 1


def test_reduction_then_manual_addition_cannot_reuse_old_fills(env):
    env.orders[0].update(state="partially_filled", accFillSz="3")
    cycle.mark_trigger_fills()
    env.pos[0]["pos"] = 1
    env.fills.append(fill("stop", 2, 10013, "close-1", "sell"))
    cycle.process_rule_triggers(now=31)
    env.fills.append(fill("manual", 1, 10014, "reopen-1"))
    env.pos[0]["pos"] = 2  # 总量比最初3张小，但子单没有新的成交，不能把加回的1张当成系统的
    cycle.mark_trigger_fills()
    assert env.guard.position_owner(INST, env.pos[0]) == "manual"
    assert cycle._trigger_reserved_margin() == 42


@pytest.mark.parametrize("older,qty", [(True, 2), (False, 4)])
def test_mixed_position_never_assigned_as_system(env, older, qty):
    env.pos[0].update(pos=qty, cTime=10000 if older else 10012)
    cycle.process_rule_triggers(now=30)
    assert not env.guard.load_state().get("owned")
    assert env.guard.position_owner(INST, env.pos[0]) == "manual"


def test_close_and_reopen_matches_historical_position_only(env):
    env.pos[0]["cTime"] = 20000
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42
    env.hist = [{"instId": INST, "posSide": "long", "cTime": "10012", "uTime": "15000", "closeTotalPos": "3"}]
    cycle.process_rule_triggers(now=35)
    assert cycle._load_pending() == {}
    assert not env.guard.load_state().get("owned")


@pytest.fixture
def two_children(env):
    env.parent["ordIdList"] = ["C", "D"]
    env.orders[0]["accFillSz"] = "1"
    env.orders.append(dict(env.orders[0], ordId="D", accFillSz="2", cTime="10013", fillTime="10014"))
    env.fills = [fill("C", 1, 10012, "first"), fill("D", 2, 10014, "second")]
    return env


def test_multi_child_totals_must_match_each_individual_order(two_children):
    env = two_children
    env.fills = [fill("C", 2, 10012, "first"), fill("D", 1, 10014, "second")]
    cycle.mark_trigger_fills()
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42
    assert not env.guard.load_state().get("owned")


@pytest.mark.parametrize("after_claim", [False, True])
def test_same_size_close_and_manual_readd_with_two_system_children(two_children, after_claim):
    env = two_children
    q = env.pos[0]
    if after_claim:
        cycle.process_rule_triggers(now=30)
        owner = env.guard.load_state()["owned"][INST + "|long"]
        assert owner["entry_order_ids"] == ["C", "D"]
        assert env.guard.position_owner(INST, q) == "system"
        assert not cycle._load_pending()
    env.fills.extend([fill("exit", 1, 10015, "closed", "sell"), fill("unrelated", 1, 10016, "manual")])
    if not after_claim:
        cycle.process_rule_triggers(now=35)
        assert not env.guard.load_state().get("owned")
        assert not cycle._load_pending()
    assert env.guard.position_owner(INST, q) == "manual"


def test_guard_after_multi_child_fill_handles_exit_and_separate_reopening(two_children, monkeypatch):
    env = two_children
    cycle.process_rule_triggers(now=30)
    env.fills.append(fill("exit", 1, 10015, "closed-one", "sell"))
    env.pos[0]["pos"] = 2
    assert env.guard.position_owner(INST, env.pos[0]) == "system"
    env.fills.append(fill("exit", 2, 10016, "closed-rest", "sell"))
    later = dict(env.pos[0], cTime=10017)
    monkeypatch.setattr(env.guard, "_plan_matches", lambda *a: True)
    assert env.guard.position_owner(INST, later) == "unknown"
    env.fills.append(fill("new-order", 2, 10017, "manual"))
    assert env.guard.position_owner(INST, later) == "manual"
    env.fills[-1]["tag"] = env.guard.SYSTEM_TAG
    assert env.guard.position_owner(INST, later) == "system"


def test_guard_after_trigger_fills_keeps_uncovered_history_unknown(two_children):
    env = two_children
    cycle.process_rule_triggers(now=30)
    env.fills = [fill("exit", .001, 10015 + i, str(i), "sell") for i in range(100)]
    assert env.guard.position_owner(INST, env.pos[0]) == "unknown"


def test_manual_opened_between_child_creation_and_its_fill_is_not_owned(env):
    env.pos[0]["cTime"] = 10011
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42 and not env.guard.load_state().get("owned")
    env.fills = [fill("C", 1, 10011, "first"), fill("C", 2, 10012, "second")]
    cycle.process_rule_triggers(now=35)
    assert env.guard.position_owner(INST, env.pos[0]) == "system"


@pytest.mark.parametrize("rc,reply", [(0, '[{"algoId":"A","sCode":"1"}]'), (0, '{"code":"1"}'),
                                    (0, '[{"algoId":"wrong","sCode":"0"}]'), (1, ""), (0, "garbled"),
                                    (0, '[{"algoId":"A","sCode":"0"}]')])
def test_cancel_ack_is_not_terminal(env, monkeypatch, rc, reply):
    env.parent.update(state="live", ordId="")
    monkeypatch.setattr(cycle, "run", lambda cmd, timeout: SimpleNamespace(returncode=rc, stdout=reply))
    pending = cycle._load_pending()
    assert not cycle._drop_pending(pending, INST, "换形态")
    assert pending[INST]["margin"] == 42 and pending[INST]["cancel_reason"] == "换形态"
    env.parent.update(state="canceled", actualSz="0")
    assert cycle._drop_pending(pending, INST, "换形态") and not pending


def test_unknown_owner_does_not_remove_protection_or_force_close(env, monkeypatch):
    g = env.guard
    p = env.pos[0]
    monkeypatch.setattr(g, "_plan_matches", lambda *args: True)
    env.parent = None
    cycle.mark_trigger_fills()
    assert g.position_owner(INST, p) == "unknown"
    actions = Mock(side_effect=AssertionError("不得撤保护、平仓或下新单"))
    monkeypatch.setattr(g, "_okx", actions)
    monkeypatch.setattr(g, "close_position_market", actions)
    monkeypatch.setattr(g, "_okx_json", lambda *args: [])
    monkeypatch.setattr(g, "open_positions", lambda inst: [p])
    monkeypatch.setattr(g, "active_algos", lambda inst: [
        {"algoId": "SL", "posSide": "long", "sz": 3, "tag": "CLI", "slTriggerPx": 99}])
    g.reconcile_algos(INST, env.log.append, 1)
    g.close_stale_positions(INST, env.log.append)
    monkeypatch.setattr(g, "open_positions", lambda inst: [])
    g.reconcile_algos(INST, env.log.append, 1)  # 仓位尚不可见，附带止损不能被当作孤儿撤掉
    assert not actions.called


def test_confirmed_owner_protection_survives_pending_and_reduction(env, monkeypatch):
    g = env.guard
    cycle.mark_trigger_fills()     # 提前认领且 pending 仍在
    env.pos[0]["pos"] = 1         # 之后止盈减仓
    env.fills.append(fill("stop", 2, 10013, "close-1", "sell"))
    assert g.position_owner(INST, env.pos[0]) == "system"
    monkeypatch.setattr(g, "open_positions", lambda inst: env.pos)
    monkeypatch.setattr(g, "active_algos", lambda inst: [])
    close = Mock(return_value=True)
    monkeypatch.setattr(g, "close_position_market", close)
    g.close_stale_positions(INST, env.log.append)
    assert close.call_count == 1


def test_adapter_uses_profile_region_and_demo_without_sending_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_OKX_PROFILE", "paper")
    for key in ("OKX_API_KEY", "OKX_SECRET_KEY", "OKX_PASSPHRASE", "OKX_DEMO", "OKX_SITE", "OKX_API_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = tmp_path / ".okx" / "config.toml"
    config.parent.mkdir()
    config.write_text('[profiles.paper]\napi_key="test-k"\nsecret_key="test-s"\npassphrase="test-p"\nsite="eea"\ndemo=true\n')
    conn = Mock()
    fake = Mock(return_value=conn)
    monkeypatch.setattr(http.client, "HTTPSConnection", fake)
    conn.getresponse.return_value.status = 200
    conn.getresponse.return_value.read.return_value = b'{"code":"0","data":[]}'
    assert READ_DETAIL("123")["code"] == "0"
    assert fake.call_args.args == ("eea.okx.com",)
    method, path = conn.request.call_args.args
    headers = conn.request.call_args.kwargs["headers"]
    assert method == "GET" and path == "/api/v5/trade/order-algo?algoId=123"
    assert headers["x-simulated-trading"] == "1"
    expected = hmac.new(b"test-s", (headers["OK-ACCESS-TIMESTAMP"] + method + path).encode(), hashlib.sha256).digest()
    assert headers["OK-ACCESS-SIGN"] == base64.b64encode(expected).decode()
    assert READ_DETAIL("123", history_inst=INST)["code"] == "0"
    method, path = conn.request.call_args.args
    assert method == "GET" and path == f"/api/v5/trade/orders-algo-history?ordType=trigger&instId={INST}&algoId=123"
    assert conn.request.call_args.kwargs["headers"]["x-simulated-trading"] == "1"
    for bad in ["https://example.invalid", "http://www.okx.com", "https://www.okx.com/a"]:
        monkeypatch.setenv("OKX_API_BASE_URL", bad)
        assert READ_DETAIL("123") is None
    assert fake.call_count == 2


@pytest.fixture
def history(env, monkeypatch):
    monkeypatch.setattr(cycle, "_trigger_algo_row", READ_PARENT)
    env.lookups = []
    env.parent.update(state="canceled", ordId="", ordIdList=[], actualSz="0")
    env.history = {"code": "0", "data": [env.parent]}
    def fetch(oid, *, history_inst=None):
        env.lookups.append((oid, history_inst))
        if history_inst:
            return env.history
        return {"code": "0", "data": []}
    monkeypatch.setattr(cycle, "_trigger_algo_detail", fetch)
    read = cycle.okx_json
    monkeypatch.setattr(cycle, "okx_json", lambda *a: [] if a[:2] == ("swap", "algo") else read(*a))
    env.cancel = Mock(return_value=SimpleNamespace(returncode=0, stdout='[{"algoId":"A","sCode":"0"}]'))
    monkeypatch.setattr(cycle, "run", env.cancel)
    return env


@pytest.mark.parametrize("status", ["canceled", "order_failed"])
def test_history_resolves_expired_parent_without_touching_same_side_manual_position(history, status):
    history.parent["state"] = status
    history.st.update(expires=20, cancel_reason="旧计划", risk=3.25)
    cycle._save_pending({INST: history.st})
    cycle.process_rule_triggers(now=35)
    assert history.lookups == [("A", None), ("A", INST)]
    assert not cycle._load_pending() and cycle._trigger_reserved_margin() == 0
    history.cancel.assert_not_called()
    assert not history.guard.load_state().get("owned")
    assert "来源 history" in cycle.LOG.read_text(encoding="utf8")


@pytest.mark.parametrize("change", [
    {"algoId": "B"}, {"instId": "foreign"}, {"ordType": "oco"}, {"posSide": "short"},
    {"side": "sell"}, {"algoClOrdId": "foreign"}, {"ordIdList": {}}, {"ordIdList": [None]},
    {"ordId": None}, {"subAlgoIdList": ["sub"]}, {"actualSz": "1"}, {"actualSz": "NaN"},
    {"state": "effective"}, {"state": "partially_failed"},
])
def test_incompatible_history_keeps_risk_and_records_reason(history, change):
    history.parent.update(change)
    history.st.update(risk=3.25, trigger_client_id="request")
    cycle._save_pending({INST: history.st})
    cycle.process_rule_triggers(now=30)
    pending = cycle._load_pending()[INST]
    assert pending["reconcile_reason"] and pending["risk"] == 3.25 and pending["margin"] == 42
    assert not history.guard.load_state().get("owned")


@pytest.mark.parametrize("kind", ["duplicate", "missing_code", "error_code", "missing_links"])
def test_incomplete_history_keeps_reservation(history, kind):
    if kind == "duplicate":
        history.history["data"].append(dict(history.parent, state="live"))
    if kind == "missing_code":
        del history.history["code"]
    if kind == "error_code":
        history.history["code"] = "1"
    if kind == "missing_links":
        del history.parent["ordId"]
        del history.parent["ordIdList"]
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42 and cycle._load_pending()[INST]["reconcile_reason"]


def test_canceled_history_with_filled_child_hands_off_after_ownership_check(history):
    history.parent.update(ordIdList=["C"], actualSz="3")
    history.orders[0]["state"] = "canceled"  # 先成交三张，余量撤掉
    history.fills[0]["ordId"] = "manual"
    cycle.process_rule_triggers(now=30)
    assert cycle._load_pending()[INST]["reconcile_reason"] == "position_owner_unverified"
    assert cycle._trigger_reserved_margin() == 42 and not history.guard.load_state().get("owned")
    history.fills[0]["ordId"] = "C"
    cycle.process_rule_triggers(now=35)
    assert not cycle._load_pending() and history.guard.position_owner(INST, history.pos[0]) == "system"


def test_later_history_cannot_erase_link_or_fills_seen_before_position_visible(history):
    history.parent.update(state="effective", ordIdList=["C"])
    history.pos = None
    cycle.mark_trigger_fills()
    from ops.export_data import sanitize_state
    pending = cycle._load_pending()[INST]
    assert pending["trigger_fill_by_order_id"] == {"C": 3}
    assert sanitize_state(pending)["trigger_fill_by_order_id"] == "<id>"
    history.parent.update(state="canceled", ordIdList=[])
    history.orders[0].update(state="canceled", accFillSz="0")
    cycle.process_rule_triggers(now=35)
    assert cycle._load_pending()[INST]["reconcile_reason"] == "child_links_regressed"
    history.parent.update(ordIdList=["C"])
    cycle.process_rule_triggers(now=40)
    assert cycle._load_pending()[INST]["reconcile_reason"] == "child_fill_regressed"


def test_effective_without_visible_child_cannot_later_become_clean_cancel(history):
    history.parent["state"] = "effective"
    cycle.process_rule_triggers(now=30)
    history.parent["state"] = "canceled"
    cycle.process_rule_triggers(now=35)
    assert cycle._load_pending()[INST]["reconcile_reason"] == "child_links_missing"


def test_malformed_sub_algo_links_can_recover_but_real_links_are_retained(history):
    history.parent["subAlgoIdList"] = [None]
    cycle.process_rule_triggers(now=30)
    assert cycle._trigger_reserved_margin() == 42
    history.parent["subAlgoIdList"] = []
    cycle.process_rule_triggers(now=35)
    assert cycle._trigger_reserved_margin() == 0
    cycle._save_pending({INST: history.st})
    history.parent["subAlgoIdList"] = ["sub"]
    cycle.process_rule_triggers(now=40)
    history.parent["subAlgoIdList"] = []
    cycle.process_rule_triggers(now=45)
    assert cycle._load_pending()[INST]["reconcile_reason"] == "sub_algo_unverified"


@pytest.mark.parametrize("consistent", [True, False])
def test_history_can_fill_missing_child_links_only_for_compatible_detail(history, monkeypatch, consistent):
    detail = dict(history.parent, state="effective")
    read = cycle._trigger_algo_detail
    def fetch(oid, **kwargs):
        return read(oid, **kwargs) if kwargs else {"code": "0", "data": [detail]}
    monkeypatch.setattr(cycle, "_trigger_algo_detail", fetch)
    if consistent:
        history.parent.update(state="effective", ordIdList=["C"])
    cycle.process_rule_triggers(now=30)
    if consistent:
        assert not cycle._load_pending() and history.guard.position_owner(INST, history.pos[0]) == "system"
    else:
        assert cycle._trigger_reserved_margin() == 42
        assert not history.guard.load_state().get("owned")


def test_unavailable_history_diagnostic_is_sanitized_and_not_relogged(history, monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("DO NOT LOG EXCEPTION CONTENT")
    monkeypatch.setattr(cycle, "_trigger_algo_detail", unavailable)
    cycle.process_rule_triggers(now=30)
    cycle.process_rule_triggers(now=35)
    reason = cycle._load_pending()[INST]["reconcile_reason"]
    assert reason == "parent_lookup/detail=unavailable,history=unavailable,cli=missing"
    log = cycle.LOG.read_text(encoding="utf8")
    assert "DO NOT LOG" not in log and log.count(reason) == 1 and "保证金 42 USDT" in log


def test_cancel_once_per_cycle_with_fresh_reads_after_cancel_and_on_next_cycle(history):
    history.history["data"] = []
    pending = {INST: history.st}
    with cycle._track_trigger_withdrawals():
        assert not cycle._drop_pending(pending, INST, "换形态")
        assert not cycle._drop_pending(pending, INST, "换形态")
        assert history.cancel.call_count == 1
    with cycle._track_trigger_withdrawals():
        assert not cycle._drop_pending(pending, INST, "换形态")
        history.history["data"] = [dict(history.parent, state="effective", ordId="C")]
        assert cycle._drop_pending(pending, INST, "换形态")
        assert history.cancel.call_count == 2
    assert history.guard.position_owner(INST, history.pos[0]) == "system"


def test_expired_trigger_still_requests_withdrawal_when_listing_unavailable(history, monkeypatch):
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: None)
    history.parent["state"] = "live"
    cycle.process_rule_triggers(now=1e8 + 100)
    history.cancel.assert_called_once()
    assert cycle._load_pending()[INST]["reconcile_reason"] == "parent_active"
    assert cycle._trigger_reserved_margin() == 42


@pytest.mark.parametrize("lag_ms", [1, 5000])
def test_trigger_claim_and_guard_allow_position_ctime_lagging_fill_time(env, lag_ms):
    """2026-12-06 ETH 实盘回归：触发子单 fillTime=10012，持仓 cTime=10012+lag_ms（1ms..5000ms）时正常认领并归属 system。"""
    env.pos[0]["cTime"] = 10012 + lag_ms
    cycle.mark_trigger_fills()
    cycle.process_rule_triggers(now=30)
    assert cycle._load_pending() == {}
    assert env.guard.position_owner(INST, env.pos[0]) == "system"


def test_trigger_closed_and_immediate_manual_reopen_within_5s_not_misclaimed(env):
    """系统触发单成交并在 5s 内已全部平仓、用户紧接着在 5s 内另开手动新仓时，不误标混合仓，能按历史平仓正常结清。"""
    env.fills.extend([
        fill("close-all", 3, 10014, "sys-exit", "sell"),
        fill("user-open", 3, 10016, "usr-open", "buy"),
    ])
    env.pos[0]["cTime"] = 10016
    env.hist = [{"instId": INST, "posSide": "long", "cTime": "10013", "uTime": "10014", "closeTotalPos": "3"}]
    cycle.process_rule_triggers(now=30)
    assert cycle._load_pending() == {}
    assert not env.guard.load_state().get("owned")
    assert not env.guard.load_state().get("mixed")
