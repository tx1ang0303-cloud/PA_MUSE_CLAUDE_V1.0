"""2026-11-29 r2.1：ops/export_data.py 导出与上传（不连 OKX、不连 GitHub）。"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import time
import urllib.error
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "export_data", Path(__file__).resolve().parents[1] / "ops" / "export_data.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def _record(symbol="ETH", conf=50, model_conf=None):
    d = {"order_type": "不下单", "order_direction": None, "entry_price": None,
         "stop_loss_price": None, "take_profit_price": None, "take_profit_price_2": None,
         "trade_confidence": conf, "trade_confidence_reasoning": "当前没有有效入场计划",
         "estimated_win_rate": None}
    if model_conf:
        d["model_trade_confidence_reasoning_before_no_order"] = model_conf
    return {
        "meta": {"timestamp_local_iso": "2026-11-29T20:37:45", "symbol": symbol,
                 "timeframe": "5m", "decision_stance": "extreme_aggressive"},
        "stage1_diagnosis": {"cycle_position": "trading_range", "direction": "neutral",
                             "market_phase": "transitioning", "transition_risk": "medium",
                             "diagnosis_confidence": 60, "gate_result": "proceed",
                             "trend_context": {"primary_direction": "bullish"}},
        "stage2_decision": {
            "decision": d,
            "terminal": {"outcome": "reject", "node_id": "10.3"},
            "next_cycle_prediction": {"direction": "bullish"},
            "decision_adjustments": [{"check": "trade_metrics",
                                      "reason": "decision prices: trader equation fails"}],
        },
        "stage2_response": {"content": '{"decision": {"trade_confidence_reasoning": "30 +结构5 = 50"}}'},
        "usage_total": {"total_tokens": 12345},
        "exception": None,
    }


def test_summarize_keeps_rejection_reason_and_model_reasoning():
    s = ex.summarize_record(_record(model_conf="30 +结构10 = 55"), "f.json")
    assert (s["symbol"], s["outcome"], s["trade_confidence"]) == ("ETH", "reject", 50)
    assert s["adjustments"][0]["check"] == "trade_metrics"
    assert s["model_trade_confidence_reasoning"] == "30 +结构10 = 55"
    assert s["transition_risk"] == "medium" and s["primary_direction"] == "bullish"


def test_summarize_old_record_falls_back_to_raw_response():
    s = ex.summarize_record(_record(model_conf=None), "f.json")
    assert "trade_confidence_reasoning" in s["model_trade_confidence_reasoning"]


def test_tail_lines(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("".join(f"line{i}\n" for i in range(100)), encoding="utf-8")
    assert ex.tail_lines(p, 3) == ["line97\n", "line98\n", "line99\n"]
    assert ex.tail_lines(tmp_path / "missing.log", 3) == []


def test_export_end_to_end(tmp_path):
    base, out_root = tmp_path / "repo", tmp_path / "out"
    pend = base / "headless_out_eth_live" / "records" / "pending"
    pend.mkdir(parents=True)
    (pend / "new.json").write_text(json.dumps(_record()), encoding="utf-8")
    old = pend / "old.json"
    old.write_text(json.dumps(_record(symbol="SOL")), encoding="utf-8")
    now = time.time()
    os.utime(old, (now - 3 * 86400, now - 3 * 86400))
    (base / "trade_journal.jsonl").write_text(
        json.dumps({"inst": "BTC-USDT-SWAP", "tier": "Tier 1",
                    "bridge_tail": "下单成功 ordId=1234567890123456789"}) + "\n", encoding="utf-8")
    (base / "auto_trade.log").write_text(
        "".join(f"2026-11-29 20:{i:02d}:00 x\n" for i in range(49))
        + "2026-11-29 20:49:00 已有同向挂单 1234567890123456789 @ 70.4，可用 812.35，跳过\n",
        encoding="utf-8")
    (base / "auto_trade_cycle.py").write_text('CONFIG_VERSION = "2026-11-29-r2.1"\n', encoding="utf-8")
    (base / "deploy_history.jsonl").write_text(
        json.dumps({"epoch": 1.0, "from": "v1", "to": "v2", "result": "ok"}) + "\nnot json\n",
        encoding="utf-8")
    (base / "auto_deploy.log").write_text("部署 v1 -> v2 订单 1234567890123\n", encoding="utf-8")

    def fake_okx(*args):
        if args[:2] == ("account", "positions-history"):
            return [{"instId": "SOL-USDT-SWAP", "realizedPnl": "-1.2", "posId": "987654321098765",
                     "uid": "123456789", "closeAvgPx": "70.1"}]
        if args[:2] == ("market", "candles"):
            return [["1", "1", "1", "1", "1", "0", "0", "0", "1"]]
        return None

    out = ex.export(base, out_root, hours=24, log_lines=10, now=now, okx=fake_okx)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["config_version"] == "2026-11-29-r2.1"
    assert m["counts"]["decisions"] == 1            # 3 天前的记录不在 24 小时窗口内
    assert m["counts"]["trade_journal.jsonl"] == 1
    assert m["counts"]["log_lines"] == 10
    assert m["counts"]["positions_history"] == 1
    # r2.3：部署记录、部署输出、导出 epoch、决策记录的 epoch
    assert m["counts"]["deploy_history.jsonl"] == 1 and m["counts"]["auto_deploy_log_lines"] == 1
    assert m["exported_at_epoch"] == round(now, 1) and "utc_offset_hours" in m
    assert m["deployed_tag"] is None                 # 测试目录不是 git 仓库
    assert json.loads((out / "deploy_history.jsonl").read_text(encoding="utf-8"))["to"] == "v2"
    assert "<id>" in (out / "auto_deploy.log").read_text(encoding="utf-8")
    with gzip.open(out / "decisions.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert rows[0]["file"] == "new.json"
    assert abs(rows[0]["epoch"] - (pend / "new.json").stat().st_mtime) < 1
    assert sorted(p.name for p in (out / "candles").iterdir()) == [
        "BTC-USDT-SWAP_5m.json", "ETH-USDT-SWAP_5m.json", "SOL-USDT-SWAP_5m.json"]
    assert (out / "tier2b_shadow.jsonl").read_text(encoding="utf-8") == ""
    # 脱敏：平仓记录不含编号，执行记录不含桥接原始输出，日志里的编号和余额已打码
    ph = json.loads((out / "positions_history.json").read_text(encoding="utf-8"))
    assert ph == [{"instId": "SOL-USDT-SWAP", "closeAvgPx": "70.1", "realizedPnl": "-1.2"}]
    journal = (out / "trade_journal.jsonl").read_text(encoding="utf-8")
    assert "bridge_tail" not in journal and "1234567890123456789" not in journal
    with gzip.open(out / "auto_trade.log.gz", "rt", encoding="utf-8") as f:
        log_text = f.read()
    assert "1234567890123456789" not in log_text and "812.35" not in log_text
    assert "<id>" in log_text and "可用 <余额>" in log_text
    assert "2026-11-29 20:49:00" in log_text and "70.4" in log_text   # 时间和价格保留


def test_sanitize_helpers():
    assert ex.sanitize_position_row({"instId": "X", "posId": "1", "uid": "2", "pnl": "3"}) == {
        "instId": "X", "pnl": "3"}
    assert ex.sanitize_journal_row({"tier": "Tier 1", "bridge_tail": "x"}) == {"tier": "Tier 1"}
    assert ex.sanitize_log_line("可用 USDT 1000.5 ordId 1234567890123") == "可用 USDT <余额> ordId <id>"


def test_entry_events_use_time_window_and_allowlisted_fields(tmp_path):
    name = "rule_entry_events.jsonl"
    end = 1_800_000_000
    event = dict(signal_key="0123456789abcdef", plan_key="1234567890123456", epoch=end,
                 symbol="ETH", system="crypto", stage="submitted", reason="approved", route="trigger",
                 bar_period="15m", bar_close_at=end-20, decided_at=end-10, submit_at=end-5, reply_at=end-4,
                 trigger_at=end-3, first_fill_at=None, last_fill_at=end-1)
    events = [dict(event, acctId="private", ordId="private", unrecognized="private"),
              dict(event, signal_key=None, reason="/private/file", last_fill_at={"path":"private"}),
              dict(event, epoch=end-3601), dict(event, epoch=end+1), dict(event, plan_key="../private")]
    data = "\n".join(json.dumps(v) for v in events) + "\n[1]\ninvalid"
    (tmp_path / name).write_text(data, encoding="utf-8")
    out = ex.export(tmp_path, tmp_path / "out", hours=1, now=end, okx=lambda *a: None)
    rows = [json.loads(v) for v in (out / name).read_text().splitlines()]
    assert rows == [event, dict(event, signal_key=None, reason=None, last_fill_at=None)]
    assert json.loads((out / "manifest.json").read_text())["counts"][name] == 2
    assert (tmp_path / name).read_text() == data


def test_local_registration_exports_only_nonnegative_latency_fields():
    event = dict(plan_key="1234567890123456", epoch=100, stage="registered", bar_to_decision_ms=0,
                 decision_to_registration_ms=-1, bar_to_registration_ms="private", unexpected="private")
    row = ex._entry_event(event, 0, 100)
    assert row["bar_to_decision_ms"] == 0
    assert row["decision_to_registration_ms"] is None and row["bar_to_registration_ms"] is None
    assert "unexpected" not in row
    assert "bar_to_decision_ms" not in ex._entry_event(dict(event, stage="attempt"), 0, 100)


def test_range_summary_export_includes_all_contracts_even_if_missing(tmp_path):
    from research import range_mtf_pool as pool
    out = ex.export(tmp_path, tmp_path / "out", hours=1, okx=lambda *a: None)
    rows = json.loads((out / "range_mtf_summary.json").read_text())["instruments"]
    assert rows.keys() == set(pool.SYMBOLS)
    assert all(row["status"] == "no_database" for row in rows.values())
    assert json.loads((out / "manifest.json").read_text())["counts"]["range_mtf_observed_symbols"] == 0
    assert not (tmp_path / "range_mtf_research").exists()


def test_range_export_failure_preserves_ordinary_export(tmp_path, monkeypatch):
    from research import range_mtf_report
    def broken(*args, **kw):
        raise OSError("private account path")
    monkeypatch.setattr(range_mtf_report, "report", broken)
    out = ex.export(tmp_path, tmp_path / "out", hours=1, okx=lambda *a: None)
    assert json.loads((out / "range_mtf_summary.json").read_text()) == {
        "mode":"research_only", "status":"unavailable"}
    counts = json.loads((out / "manifest.json").read_text())["counts"]
    assert counts["decisions"] == 0 and counts["range_mtf_observed_symbols"] is None


def test_upload_uses_bearer_and_contents_api(tmp_path):
    d = tmp_path / "2026-11-30_060000"
    (d / "candles").mkdir(parents=True)
    (d / "manifest.json").write_text("{}", encoding="utf-8")
    (d / "candles" / "BTC-USDT-SWAP_5m.json").write_text("[]", encoding="utf-8")
    seen = []

    class Resp:
        status = 201

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=0):
        seen.append(req)
        if req.get_method() == "GET":   # r3.24.1 github_get_sha：新文件 → 404 → 不带 sha 走创建
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return Resp()

    assert ex.upload_dir(d, "owner/data", "hsurr:placeholder", opener=opener) == 2
    puts = [r for r in seen if r.get_method() == "PUT"]
    gets = [r for r in seen if r.get_method() == "GET"]
    assert len(puts) == 2 and len(gets) == 2          # 每个文件先 GET 查 sha、再 PUT
    assert all(r.get_header("Authorization") == "Bearer hsurr:placeholder" for r in seen)
    assert sorted(r.full_url for r in puts)[0].endswith(
        "/repos/owner/data/contents/2026-11-30_060000/candles/BTC-USDT-SWAP_5m.json")
    assert set(json.loads(puts[0].data.decode("utf-8"))) == {"message", "content"}   # 新文件不带 sha


def test_upload_includes_sha_when_file_exists(tmp_path):
    # r3.24.1（用户指出的 422）：往已存在路径重传——GET 拿到 sha → PUT 带上 sha，否则 GitHub 返回 422
    d = tmp_path / "2026-11-30_060000"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{}", encoding="utf-8")
    puts = []

    class Resp:
        status = 200

        def __init__(self, payload=b""):
            self._p = payload

        def read(self):
            return self._p

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=0):
        if req.get_method() == "GET":
            return Resp(json.dumps({"sha": "abc123"}).encode("utf-8"))   # 文件已存在，返回 sha
        puts.append(req)
        return Resp()

    assert ex.upload_dir(d, "owner/data", "hsurr:placeholder", opener=opener) == 1
    assert json.loads(puts[0].data.decode("utf-8")).get("sha") == "abc123"


def test_state_files_are_exported_with_ids_masked(tmp_path):
    base = tmp_path / "vm"
    base.mkdir()
    (base / "range_state.json").write_text(json.dumps({"SOXL-USDT-SWAP": {"orders": {"long": {
        "ord_id": "3191234567890123", "px": 38.05}}, "filled": {}}}), encoding="utf-8")
    (base / "rules_pending.json").write_text(json.dumps({"SOL-USDT-SWAP": {"algo_id": "998877665544", "entry": 70.5}}),
                                             encoding="utf-8")
    (base / "trade_state.json").write_text(json.dumps({"owned": {"SOL-USDT-SWAP|long": {"cTime": 1.0}},
                                                     "secret_like": {"x": 1}}), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    counts = {}
    ex._export_state_files(base, out, counts)
    rs = json.loads((out / "state" / "range_state.json").read_text(encoding="utf-8"))
    assert rs["SOXL-USDT-SWAP"]["orders"]["long"] == {"ord_id": "<id>", "px": 38.05}
    rp = json.loads((out / "state" / "rules_pending.json").read_text(encoding="utf-8"))
    assert rp["SOL-USDT-SWAP"]["algo_id"] == "<id>" and rp["SOL-USDT-SWAP"]["entry"] == 70.5
    ts = json.loads((out / "state" / "trade_state.json").read_text(encoding="utf-8"))
    assert set(ts) == {"owned"}                                     # 只导出白名单里的键
    assert json.loads((out / "state" / "manual_busy.json").read_text(encoding="utf-8")) == {}   # 没有文件：空
    assert "3191234567890123" not in (out / "state" / "range_state.json").read_text(encoding="utf-8")
