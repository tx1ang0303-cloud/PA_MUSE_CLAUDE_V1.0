"""Manual SOXL risk controls, offline. No order reaches a real venue."""
from decimal import Decimal
import pytest
from test_r32_staged_exits import FakeEx, _wire, tg  # noqa: F401

INST = "SOXL-USDT-SWAP"
KEY = INST + "|long"


def position(**changes):
    p = dict(instId=INST, posSide="long", pos="10", avgPx="43.35",
             liqPx="41.48", cTime="1000", mgnMode="isolated")
    return dict(p, **changes)


def setup(monkeypatch, tg, p=None, live=43.35):
    ex = FakeEx(positions=[p or position()], price=live)
    _wire(monkeypatch, tg, ex)
    monkeypatch.setattr(tg, "position_owner", lambda *_: "manual")
    logs = []
    run = lambda: tg.protect_manual_positions(INST, logs.append, 0.01)
    rec = lambda key=KEY: tg.load_state()["manual_guard"][key]
    return ex, run, rec, logs


@pytest.mark.parametrize("side,old,avg,raw,expected", [
    ("long", 41.95, 42.92, 41.54, 41.95),
    ("short", 44.05, 43.08, 44.46, 44.05),
])
def test_never_loosen_observed_stop(tg, side, old, avg, raw, expected):
    px, b = tg._manual_risk_target(side, avg, 10, [raw, old], "14", .01)
    assert px == expected and b == "14"


@pytest.mark.parametrize("side,target", [("long", 41.70), ("short", 42.30)])
def test_round_towards_safety(tg, side, target):
    px, _ = tg._manual_risk_target(side, 42, 3, [], "1", .05)
    assert px == target


@pytest.mark.parametrize("corrupt", ["-0.01", "inf", "nan", "bad"])
def test_bad_budget_does_not_rebaseline(tg, corrupt):
    with pytest.raises(ValueError):
        tg._manual_risk_target("long", 42, 1, [40], corrupt, .01)


def test_add_and_reduce_preserve_budget_and_floor_across_disk_roundtrips(monkeypatch, tg):
    ex, run, rec, _ = setup(monkeypatch, tg)
    run()
    assert rec()["floor_px"] == 41.95
    assert Decimal(rec()["risk_budget_px_qty"]) == 14
    # First price suggested by liquidation policy was 41.95. Recomputed
    # fallback would be 41.54. Budget instead requires 42.22 after doubling.
    ex.positions = [position(pos="20", avgPx="42.92", liqPx="41.08")]
    ex.price = 42.92
    run()
    assert rec()["floor_px"] == 42.22
    assert ex.sls() == [(42.22, 20)]
    ex.positions = [dict(ex.positions[0], pos="2")]
    run()
    assert rec()["floor_px"] == 42.22
    assert Decimal(rec()["risk_budget_px_qty"]) == 14
    # When terminal cancellation is confirmed, recreate at the locked trigger.
    monkeypatch.setattr(tg, "_manual_terminal", lambda *a, **kw: True)
    ex.algos.clear()
    run()
    assert rec()["floor_px"] == 42.22
    assert ex.sls() == [(42.22, 2)]


def test_add_same_average_and_missing_ctime_keeps_lifecycle(monkeypatch, tg):
    ex, run, rec, _ = setup(monkeypatch, tg)
    run()
    ex.positions = [position(cTime="", pos="20")]
    run()
    assert rec()["cTime"] == 1000
    assert Decimal(rec()["risk_budget_px_qty"]) == 14
    assert rec()["floor_px"] >= 41.95


def test_known_new_position_within_one_second_is_new_budget(monkeypatch, tg):
    ex, run, rec, _ = setup(monkeypatch, tg)
    run()
    monkeypatch.setattr(tg, "_manual_terminal", lambda *a, **kw: True)
    ex.algos.clear()
    ex.positions = [position(cTime="1001", avgPx="40", liqPx="38", pos="2")]
    ex.price = 40
    run()
    assert rec()["floor_px"] == 38.5
    assert Decimal(rec()["risk_budget_px_qty"]) == 3


def test_reverse_and_then_flat_clear_obsolete_state(monkeypatch, tg):
    ex, run, rec, _ = setup(monkeypatch, tg)
    run()
    monkeypatch.setattr(tg, "_manual_terminal", lambda *a, **kw: True)
    ex.algos.clear()
    ex.positions = [position(cTime="1002", posSide="short", avgPx="40", liqPx="42", pos="2")]
    ex.price = 40
    run()
    assert KEY not in tg.load_state()["manual_guard"]
    assert rec(INST+"|short")["floor_px"] == 41.5
    ex.positions = [dict(ex.positions[0], pos="4")]
    run()
    assert rec(INST+"|short")["floor_px"] == 40.75
    ex.positions = []
    ex.algos.clear()
    run()
    assert tg.load_state()["manual_guard"] == {}


def test_crossed_budget_alerts_without_cancel_or_market_close(monkeypatch, tg):
    ex, run, rec, logs = setup(monkeypatch, tg)
    run()
    original = ex.sls()
    before = len(ex.calls), len(ex.placed)
    ex.price = 42.10
    ex.positions = [position(pos="20", avgPx="42.92", liqPx="41.08")]
    run()
    assert rec()["floor_px"] == 42.22 and not rec().get("confirmed")
    assert "预算" in logs[-1] and ex.sls() == original
    assert (len(ex.calls),len(ex.placed)) == before


def test_migrate_previous_size_from_active_system_stop(monkeypatch, tg):
    ex, run, rec, _ = setup(monkeypatch, tg)
    run()
    state = tg.load_state()
    for field in ("risk_budget_px_qty", "floor_px", "qty"):
        state["manual_guard"][KEY].pop(field)
    tg.save_state(state)
    ex.positions = [position(pos="20", avgPx="42.92", liqPx="41.08")]
    ex.price = 42.92
    run()
    assert rec()["floor_px"] == 42.22
    assert Decimal(rec()["risk_budget_px_qty"]) == 14


def test_user_full_size_cutoff_and_partial_coverage(tg):
    user = [dict(slTriggerPx="42", sz="2"), dict(slTriggerPx="41", sz="5")]
    assert tg._manual_full_cover_px(user, "long", 2) == 42
    assert tg._manual_full_cover_px(user, "long", 7) == 41
    assert tg._manual_full_cover_px(user, "short", 5) == 41
    assert tg._manual_full_cover_px(user, "short", 8) is None


def test_budget_not_rewritten_by_mark_or_leverage(monkeypatch, tg):
    ex, run, rec, _ = setup(monkeypatch, tg)
    run()
    ex.positions = [position(lever="2", liqPx="30")]
    run()
    assert rec()["floor_px"] == 41.95 and Decimal(rec()["risk_budget_px_qty"]) == 14
    ex.positions = [position(lever="2", liqPx="30", pos="100")]
    run()
    assert rec()["floor_px"] == 43.21 and Decimal(rec()["risk_budget_px_qty"]) == 14


def test_invalid_stored_budget_is_reported_and_keeps_live_stop(monkeypatch, tg):
    ex, run, rec, logs = setup(monkeypatch, tg)
    run()
    state = tg.load_state()
    state["manual_guard"][KEY]["risk_budget_px_qty"] = "NaN"
    tg.save_state(state)
    before = ex.sls()
    run()
    assert rec()["error"] == "invalid_risk_state" and not rec()["confirmed"]
    assert "ALERT" in logs[-1] and ex.sls() == before


def test_soxl_policy_does_not_add_budget_to_another_instrument(monkeypatch, tg):
    inst = "NVDA-USDT-SWAP"
    ex, _, rec, _ = setup(monkeypatch, tg, position(instId=inst))
    tg.protect_manual_positions(inst, lambda _: None, .01)
    assert ex.sls() == [(41.95, 10)]
    assert "risk_budget_px_qty" not in rec(inst+"|long")


CAP = "PA_SOXL_MANUAL_MAX_RISK_USDT"


@pytest.mark.parametrize("side,target", [("long", 42.85), ("short", 43.85)])
def test_cap_provides_first_stop_without_liq_or_existing_stop(monkeypatch, tg, side, target):
    monkeypatch.setenv(CAP, "5.03")
    ex, run, rec, _ = setup(monkeypatch, tg, position(posSide=side, liqPx=""))
    assert run()
    saved = rec(INST + "|" + side)
    assert saved["px"] == target and saved["confirmed"]
    assert Decimal(saved["risk_budget_px_qty"]) == 5
    assert len(ex.placed) == 1


def test_cap_and_initial_plan_take_smaller_then_tighten_only(monkeypatch, tg):
    monkeypatch.setenv(CAP, "100")
    ex, run, rec, _ = setup(monkeypatch, tg)
    assert run() and Decimal(rec()["risk_budget_px_qty"]) == 14
    monkeypatch.setenv(CAP, "4")
    assert run() and rec()["px"] == 42.95
    monkeypatch.setenv(CAP, "200")
    ex.positions = [position(pos="20")]
    assert run() and rec()["px"] == 43.15
    monkeypatch.delenv(CAP)
    assert run() and Decimal(rec()["risk_budget_px_qty"]) == 4
    assert len(ex.placed) == 1


def test_crossed_configured_cap_alerts_and_preserves_previous_stop(monkeypatch, tg):
    monkeypatch.delenv(CAP, raising=False)
    ex, run, rec, logs = setup(monkeypatch, tg)
    assert run()
    initial = ex.sls()
    ex.price = 42.5
    monkeypatch.setenv(CAP, "5")
    assert not run()
    assert rec()["floor_px"] == 42.85 and not rec()["confirmed"]
    assert ex.sls() == initial and not ex.calls and "ALERT" in logs[-1]
    monkeypatch.delenv(CAP)
    assert not run()
    ex.price = 43.1
    assert run() and rec()["px"] == 42.85 and len(ex.placed) == 1


@pytest.mark.parametrize("bad", ["0", "-1", "", "NaN", "inf", "abc"])
def test_invalid_config_warns_and_retains_ordinary_guard(monkeypatch, tg, bad):
    monkeypatch.setenv(CAP, bad)
    ex, run, rec, logs = setup(monkeypatch, tg)
    assert run() and rec()["px"] == 41.95
    assert any(CAP in msg and "ALERT" in msg for msg in logs)


def test_cap_uses_contract_value_and_is_soxl_only(monkeypatch, tg):
    monkeypatch.setenv(CAP, "5")
    ex, _, rec, logs = setup(monkeypatch, tg)
    assert tg.protect_manual_positions(INST, logs.append, .01, 2.0)
    assert rec()["px"] == 43.10
    other = "NVDA-USDT-SWAP"
    ex, _, _, logs = setup(monkeypatch, tg, position(instId=other))
    tg.protect_manual_positions(other, logs.append, .01)
    assert ex.sls() == [(41.95, 10)]


def test_cap_never_confirms_price_beyond_known_liquidation(monkeypatch, tg):
    monkeypatch.setenv(CAP, "100")
    ex, run, rec, logs = setup(monkeypatch, tg, live=41.49)
    # No quoted tick exists strictly between the 41.48 liquidation and 41.49 market.
    assert not run() and not ex.placed
    assert not rec()["confirmed"] and "强平" in logs[-1]
