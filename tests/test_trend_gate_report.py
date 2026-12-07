import json
from copy import deepcopy

import auto_trade_cycle as cycle
import pa_rules_run as runner
from research.trend_gate_report import summarize


def _result(h4, day, probe="trade"):
    return {"epoch": 100, "inst": "BTC-USDT-SWAP", "system": "crypto",
            "outcome": "trade" if h4 and day else "wait", "plan": None,
            "macro_context": {"4h": {"available": h4 is not None, "aligned": h4},
                              "1d": {"available": day is not None, "aligned": day}},
            "macro_probe": {"status": "evaluated", "downstream_outcome": probe}}


def test_counterfactual_report_keeps_missing_context_unknown():
    rows = [_result(True, True), _result(True, False), _result(False, True),
            _result(False, False), _result(None, True), _result(False, True, "reject"),
            dict(_result(True, True), epoch=1), dict(_result(True, True), inst="LTC-USDT-SWAP")]
    r = summarize([json.dumps(v) for v in rows] + ["bad"], 10, 110)
    c = r["totals"]
    assert c["evaluations"] == 6
    assert c["macro_missing_context"] == 1 and c["macro_blocked"] == 4
    assert c["baseline_candidates"] == 1
    assert c["4h_only_candidates"] == 2 and c["daily_only_candidates"] == 2
    assert c["either_candidates"] == 3 and c["no_macro_candidates"] == 4
    assert c["probe_reject"] == 1 and c["macro_probe_candidates"] == 3
    assert c["outcome_trade"] == 1
    assert len(r["instruments"]) == 1


def test_probe_query_error_cannot_replace_original_decision(monkeypatch):
    row = _result(False, True)
    original = deepcopy(row)
    def fail(*args, **kwargs):
        raise RuntimeError("mock")
    monkeypatch.setattr(runner.brooks_rules, "decide", fail)
    runner._attach_macro_probe(row, None, 1, None, "均衡", None, {}, {})
    assert row == dict(original, macro_probe={"status": "error"})


def test_missing_context_never_recomputed(monkeypatch):
    row = _result(None, True)
    def trap(*args, **kwargs):
        raise AssertionError("must not run")
    monkeypatch.setattr(runner.brooks_rules, "decide", trap)
    runner._attach_macro_probe(row, None, 1, None, "均衡", None, None, {})
    assert row["macro_probe"] == {"status": "missing_context"}


def test_research_rows_cannot_create_or_cancel_pending(monkeypatch):
    inst = "BTC-USDT-SWAP"
    pending = {inst: {"algo_id": "old", "system": "crypto"}}
    monkeypatch.setattr(cycle, "_load_pending", lambda: pending)
    monkeypatch.setattr(cycle, "_load_range", lambda: {})
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    calls = []
    for name in ("_drop_pending", "place_rule_trigger", "execute_rule_setup"):
        monkeypatch.setattr(cycle, name, lambda *a, **k: calls.append((a, k)))
    row = {"symbol": "BTC", "system": "crypto", "outcome": "observe",
           "research_only": True, "plan": {"entry_price": 1}}
    assert cycle.register_rule_setups([row]) == pending
    assert not calls


def test_export_summary_is_json(monkeypatch, tmp_path):
    import ops.export_data as ex
    base, out = tmp_path / "base", tmp_path / "export"
    base.mkdir()
    (base / "rules_shadow.jsonl").write_text(json.dumps(dict(_result(False, True), epoch=1796500000)) + "\n", encoding="utf8")
    # All exchange queries replaced by an empty fake. No source credentials read.
    result = ex.export(base, out, 1, now=1796500001, okx=lambda *a, **k: [])
    path = result / "trend_gate_summary.json"
    doc = json.loads(path.read_text(encoding="utf8"))
    assert doc["totals"]["daily_only_candidates"] == 1
    assert json.loads((result / "manifest.json").read_text(encoding="utf8"))["counts"]["trend_gate_evaluations"] == 1
