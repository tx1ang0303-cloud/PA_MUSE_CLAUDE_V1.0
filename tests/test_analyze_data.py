"""2026-11-29 r2.3：ops/analyze_data.py（合并多次导出、按版本归属、费率、R、影子单回放、触发器）。"""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "analyze_data", Path(__file__).resolve().parents[1] / "ops" / "analyze_data.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

T0 = 1796000000.0   # 任意基准时间（epoch 秒）


def _export(root: Path, name: str, decisions=(), log=(), positions=(), journal=(), shadow=(),
            deploys=(), candles=None, manifest=None):
    d = root / name
    (d / "candles").mkdir(parents=True)
    with gzip.open(d / "decisions.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in decisions:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gzip.open(d / "auto_trade.log.gz", "wt", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in log)
    (d / "positions_history.json").write_text(json.dumps(list(positions)), encoding="utf-8")
    for fname, rows in (("trade_journal.jsonl", journal), ("tier2b_shadow.jsonl", shadow),
                        ("deploy_history.jsonl", deploys)):
        (d / fname).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                               encoding="utf-8")
    for inst, rows in (candles or {}).items():
        (d / "candles" / f"{inst}_5m.json").write_text(json.dumps(rows), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(manifest or {"config_version": "2026-11-29-r2.2"}),
                                     encoding="utf-8")
    return d


def _dec(file, ts, outcome="wait", conf=40, epoch=None, symbol="ETH", **kw):
    r = {"file": file, "ts": ts, "symbol": symbol, "timeframe": "15m", "outcome": outcome,
         "trade_confidence": conf, "adjustments": [], "usage": {"total_tokens": 1000}}
    if epoch is not None:
        r["epoch"] = epoch
    r.update(kw)
    return r


# 实盘 SOL 那单（Muse 核对过：入场挂单 0.02% + 出场吃单 0.05%，手续费 1.1536）
SOL = {"instId": "SOL-USDT-SWAP", "posSide": "short", "direction": "short", "lever": "33.0",
       "openAvgPx": "70.52", "closeAvgPx": "70.4350363403163745", "openMaxPos": "23.39",
       "closeTotalPos": "23.39", "realizedPnl": "0.8336696900000004", "pnl": "1.9873000000000004",
       "pnlRatio": "0.016678824020766", "fee": "-1.15363031", "fundingFee": "0"}


def test_merge_dedups_overlapping_exports(tmp_path):
    log_a = [f"2026-11-29 01:0{i}:00 行{i}" for i in range(7)]
    log_b = log_a[2:] + ["2026-11-29 01:07:00 行7", "2026-11-29 01:08:00 行8"]
    pos2 = dict(SOL, cTime="2", uTime="3")
    _export(tmp_path, "2026-11-29_060000", decisions=[_dec("a", "t1"), _dec("b", "t2")], log=log_a,
            positions=[dict(SOL, cTime="1", uTime="2")], journal=[{"inst": "X", "epoch": 1}])
    _export(tmp_path, "2026-11-30_060000", decisions=[_dec("b", "t2"), _dec("c", "t3")], log=log_b,
            positions=[dict(SOL, cTime="1", uTime="2"), pos2], journal=[{"inst": "X", "epoch": 1}])
    data = an.merge(an.load_all(tmp_path))
    assert [d["file"] for d in data["decisions"]] == ["a", "b", "c"]
    assert data["log"] == log_a + log_b[-2:]          # 重叠的日志只算一次
    assert len(data["positions"]) == 2 and len(data["journal"]) == 1


def test_new_log_lines_when_log_rotated():
    assert an.new_log_lines(["x1", "x2"], ["y1", "y2"]) == ["y1", "y2"]
    assert an.new_log_lines(None, ["y1"]) == ["y1"]


def test_versions_from_deploy_history(tmp_path):
    deploys = [{"epoch": T0, "from": "v2026.11.29-r2.2", "to": "v2026.11.29-r2.3", "result": "ok"}]
    decisions = [_dec("old", "t0"), _dec("before", "t1", epoch=T0 - 600),
                 _dec("after", "t2", epoch=T0 + 600)]
    positions = [dict(SOL, cTime=str(int((T0 - 7200) * 1000)), uTime=str(int((T0 - 7000) * 1000))),
                 dict(SOL, cTime=str(int((T0 + 900) * 1000)), uTime=str(int((T0 + 1800) * 1000)))]
    _export(tmp_path, "2026-11-30_060000", decisions=decisions, positions=positions, deploys=deploys,
            manifest={"config_version": "2026-11-29-r2.3"})
    data = an.merge(an.load_all(tmp_path))
    info = an.attribute_versions(data)
    assert {d["file"]: d["_version"] for d in data["decisions"]} == {
        "old": an.LEGACY, "before": "2026-11-29-r2.2", "after": "2026-11-29-r2.3"}
    assert [p["_version"] for p in data["positions"]] == [an.LEGACY, "2026-11-29-r2.3"]
    assert info["current"] == "2026-11-29-r2.3"


def test_tag_to_config():
    assert an.tag_to_config("v2026.11.29-r2.3") == "2026-11-29-r2.3"
    assert an.tag_to_config("v2026.12.02-r3") == "2026-12-02-r3"
    assert an.tag_to_config("abc1234") == "abc1234"


def test_fee_rate_matches_live_sol_trade():
    m = an.position_metrics(dict(SOL, cTime="1", uTime="2"), an.DEFAULT_CT_VAL, {})
    assert m["notional"] == pytest.approx(70.52 * 23.39)
    assert m["fee_rate"] == pytest.approx(0.000699, abs=2e-6)     # 0.02% + 0.05% ≈ 0.07%
    # 面值表里没有的标的用保证金法：realizedPnl / pnlRatio × 杠杆
    m2 = an.position_metrics(dict(SOL, instId="ZZZ-USDT-SWAP", cTime="1", uTime="2"), {}, {})
    assert m2["notional"] == pytest.approx(70.52 * 23.39, rel=0.001)


def test_journal_link_gives_r_and_mfe():
    open_ms, close_ms = (T0 + 600) * 1000, (T0 + 3600) * 1000
    pos = dict(SOL, cTime=str(int(open_ms)), uTime=str(int(close_ms)))
    journal = [{"epoch": T0, "inst": "SOL-USDT-SWAP", "side": "short", "entry": 70.52, "stop": 70.80,
                "tier": "Tier 1", "confidence": 62, "config_version": "2026-11-29-r2.3"}]
    links = an.link_journal([pos], journal, stale_minutes=120)
    assert links == {0: journal[0]}
    bars = [(int(open_ms + 300000 * i), 70.5, 70.6, 70.30 if i == 3 else 70.45, 70.5) for i in range(10)]
    m = an.position_metrics(pos, an.DEFAULT_CT_VAL, {"SOL-USDT-SWAP": bars}, links[0])
    risk_pct = 0.28 / 70.52
    assert m["risk_pct"] == pytest.approx(risk_pct)
    assert m["net_r"] == pytest.approx(0.83367 / (risk_pct * 70.52 * 23.39), rel=1e-3)
    assert m["mfe_pct"] == pytest.approx((70.52 - 70.30) / 70.52)
    assert m["mfe_r"] == pytest.approx(m["mfe_pct"] / risk_pct)
    # 方向不同、或开仓时间超出挂单有效期的不对
    assert an.link_journal([dict(pos, direction="long", posSide="long")], journal, 120) == {}
    late = dict(pos, cTime=str(int((T0 + 3 * 3600) * 1000)))
    assert an.link_journal([late], journal, 120) == {}


def _bars(rows, start=0):
    return [(start + 300000 * i, *r) for i, r in enumerate(rows)]


def test_replay_plan_outcomes():
    plan = {"entry_price": 100, "stop_loss_price": 99, "take_profit_price": 102, "order_direction": "做多"}
    flat = (100.5, 100.8, 100.2, 100.5)
    # 第 2 根回踩成交，第 4 根到 TP1：2R − 成本 0.1R
    tp = _bars([flat, (100.4, 100.6, 99.9, 100.2), flat, (101, 102.2, 100.8, 102)] + [flat] * 100)
    assert an.replay_plan(plan, 0, tp, 0.001) == {"result": "止盈", "r": 1.9}
    sl = _bars([flat, (100.4, 100.6, 99.9, 100.2), (100, 100.1, 98.9, 99)] + [flat] * 100)
    assert an.replay_plan(plan, 0, sl, 0.001) == {"result": "止损", "r": -1.1}
    # 成交那根同时碰到止损：按止损算（保守）
    both = _bars([(100.4, 102.5, 98.8, 100)] + [flat] * 100)
    assert an.replay_plan(plan, 0, both, 0.001)["result"] == "止损"
    assert an.replay_plan(plan, 0, _bars([flat] * 30), 0.001) == {"result": "未成交"}
    assert an.replay_plan(plan, 0, _bars([flat] * 5), 0.001) == {"result": "数据不足"}
    assert an.replay_plan({"entry_price": 1}, 0, tp, 0.001) == {"result": "价格不全"}


def test_log_funnel_split_by_version():
    lines = [
        "2026-11-28 10:00:00 === 周期开始 ===",
        "2026-11-28 10:00:30 [ETH-USDT-SWAP] PA 决策：outcome=trade 方向=做空 类型=限价单 信心=55 入场=1",
        "2026-11-28 10:00:31 [ETH-USDT-SWAP] Tier 2a：护栏通过：本标的已用 0，全部已用 0，可用 <余额>，本次新增 25.0。执行桥接。",
        "2026-11-29 22:00:00 === 周期开始 === 配置版本 2026-11-29-r2.3",
        "2026-11-29 22:00:05 [BTC-USDT-SWAP] 15m 波动 0.140% 低于 0.15%，结构止损难以达到最小止损距离，跳过本轮 PA（不调用模型，省 token）。",
        "2026-11-29 22:00:06 [SOL-USDT-SWAP] 15m 波动 0.230%，进入本轮 PA。",
        "2026-11-29 22:00:40 [SOL-USDT-SWAP] PA 决策：outcome=reject 方向=None 类型=不下单 信心=52 入场=None",
    ]
    by = an.split_log_by_version(lines)
    assert set(by) == {an.PRE_R2, "2026-11-29-r2.3"}
    old, new = an.log_funnel(by[an.PRE_R2]), an.log_funnel(by["2026-11-29-r2.3"])
    assert (old["周期数"], old["决策 trade"], old["执行桥接"]) == (1, 1, 1)
    assert (new["决策 reject"], new["预筛：波动太小"], new.get("执行桥接", 0)) == (1, 1, 0)
    atr = an.atr_outcomes(by["2026-11-29-r2.3"])
    assert atr["0.20%–0.25%"] == {"PA": 1, "reject": 1}
    assert atr["0.00%–0.15%"] == {"预筛跳过": 1}


def test_classify_adjustment():
    c = an.classify_adjustment
    assert c({"reason": "decision prices: stop distance 0.05% of entry is below minimum 0.30%"}) == "止损距离小于最小值"
    assert c({"reason": "decision prices: trader equation fails at 53% win rate after ~0.10% round-trip cost"}) \
        == "交易者方程（扣成本后）不通过"
    assert c({"reason": "decision prices: trader equation fails at 50% win rate (risk=1"}) == "交易者方程不通过"
    assert c({"reason": "decision prices: risk_reward 0.8 : 1 is below minimum 1.00:1"}) == "盈亏比低于下限"
    assert c({"check": "x", "reason": "something 123 else"}).startswith("x：something N")


def test_analyze_end_to_end_and_cost_trigger(tmp_path):
    # 当前版本 20 笔盈利平仓、往返费率都是 0.04%（未给仓库时两侧假设都是 0.1%）→ T1 命中：盈利侧高估
    positions = []
    for i in range(20):
        ct = (T0 + 3600 * i) * 1000
        positions.append({"instId": "BTC-USDT-SWAP", "direction": "long", "posSide": "long", "lever": "10",
                          "openAvgPx": "60000", "closeAvgPx": "60060", "closeTotalPos": "1",
                          "pnl": "0.6", "fee": "-0.24", "realizedPnl": "0.36", "pnlRatio": "0.006",
                          "fundingFee": "0", "cTime": str(int(ct)), "uTime": str(int(ct + 600000))})
    decisions = [_dec(f"d{i}", f"t{i}", outcome="wait", conf=35 + i % 20, epoch=T0 + 60 * i)
                 for i in range(160)]
    log = ["2026-11-29 22:00:00 === 周期开始 === 配置版本 2026-11-29-r2.3"]
    _export(tmp_path, "2026-11-30_060000", decisions=decisions, positions=positions, log=log,
            manifest={"config_version": "2026-11-29-r2.3", "exported_at_epoch": T0 + 86400})
    m = an.analyze(tmp_path, repo=None, now=T0 + 90000)
    t = {x["id"]: x for x in m["triggers"]}
    assert t["T1"]["status"] == "命中" and "可下调到 0.040%" in t["T1"]["detail"]
    assert t["T0"]["status"] == "正常"
    assert t["T5"]["status"] in ("命中", "正常")          # 160 条决策，样本够了
    assert m["positions_all"]["fee_rate"]["p50"] == pytest.approx(0.0004)
    text = an.render(m)
    assert "## 6. 触发器" in text and "成本假设校准" in text
    # 数据中断：最新导出超过 30 小时
    m2 = an.analyze(tmp_path, repo=None, now=T0 + 86400 + 31 * 3600)
    assert {x["id"]: x for x in m2["triggers"]}["T0"]["status"] == "命中"


def test_cli_writes_report_and_json(tmp_path):
    _export(tmp_path / "data", "2026-11-30_060000", decisions=[_dec("a", "t1")])
    md, js = tmp_path / "r.md", tmp_path / "m.json"
    assert an.main(["--data", str(tmp_path / "data"), "--repo", str(Path(__file__).resolve().parents[1]),
                    "--out-md", str(md), "--out-json", str(js)]) == 0
    assert md.read_text(encoding="utf-8").startswith("# PA 系统数据分析")
    m = json.loads(js.read_text(encoding="utf-8"))
    assert m["constants"]["COST_WIN_PCT"] == pytest.approx(0.0005)     # 从仓库源码读到的（r2.4）
    assert m["constants"]["COST_LOSS_PCT"] == pytest.approx(0.0009)
    assert m["constants"]["CONFIG_VERSION"].startswith("2026-")


def test_funnel_patterns_still_match_cycle_log_texts():
    # 周期脚本的日志文字改了，漏斗统计会悄悄变成 0；这里核对关键文字还在源码里
    src = (Path(__file__).resolve().parents[1] / "auto_trade_cycle.py").read_text(encoding="utf-8")
    bridge_src = (Path(__file__).resolve().parents[1] / "pa_agent_bridge_live_soxl.py").read_text(encoding="utf-8")
    for text in ("止盈限价挂单已挂上", "止盈退回条件单"):
        assert text in bridge_src, text
    for text in ("PA 决策：outcome=", "执行桥接。", "结构止损难以达到最小止损距离", "暂停开新仓",
                 "对冲已关闭", "计划信心 {conf} 不在", "趋势确认否决", "桥接校验未通过", "进入本轮 PA",
                 "=== 周期开始 === 配置版本"):
        assert text in src, text


def test_cost_trigger_keeps_assumption_when_fees_match_and_capture_ratio(tmp_path):
    # 实盘常见的挂单进 + 吃单出 ≈0.07%：加 0.02% 滑点余量 ≈0.09%，和假设 0.10% 相符 → 不改
    positions, candles = [], []
    for i in range(20):
        ct = (T0 + 3600 * i) * 1000
        positions.append({"instId": "BTC-USDT-SWAP", "direction": "long", "posSide": "long", "lever": "10",
                          "openAvgPx": "60000", "closeAvgPx": "60060", "closeTotalPos": "1",
                          "pnl": "0.6", "fee": "-0.42", "realizedPnl": "0.18", "pnlRatio": "0.003",
                          "fundingFee": "0", "cTime": str(int(ct)), "uTime": str(int(ct + 1800000))})
        # 持仓期间最高到 60300（浮盈 0.5%），最终只保住 0.1% → 保住比例 20%
        candles += [[str(int(ct + 300000 * k)), "60000", "60300" if k == 2 else "60050", "59990", "60040",
                     "1", "1", "1", "1"] for k in range(6)]
    _export(tmp_path, "2026-11-30_060000", positions=positions, decisions=[_dec("a", "t", epoch=T0)],
            candles={"BTC-USDT-SWAP": candles},
            manifest={"config_version": "2026-11-29-r2.3", "exported_at_epoch": T0 + 86400})
    m = an.analyze(tmp_path, repo=None, now=T0 + 86400)
    t1 = {x["id"]: x for x in m["triggers"]}["T1"]
    assert t1["status"] == "未命中" and "相符" in t1["detail"]
    pa = m["positions_all"]
    assert pa["fee_rate_maker_share"] == 1.0
    assert pa["capture"]["n"] == 20 and pa["capture"]["p50"] == pytest.approx(0.2)
    assert "浮盈保住比例" in an.render(m)


def test_manual_trades_are_split_out(tmp_path):
    # 2026-11-30 自动审查：系统单对得上执行记录；执行记录开始之后开的、对不上的是用户的手动单，单独列、不进触发器
    def pos(inst, ct, realized, fee="-0.1", liq="0"):
        return {"instId": inst, "direction": "long", "posSide": "long", "lever": "10", "openAvgPx": "100",
                "closeAvgPx": "101", "closeTotalPos": "1", "pnl": str(realized), "fee": fee, "realizedPnl": str(realized),
                "pnlRatio": "0.01", "fundingFee": "0", "liqPenalty": liq, "cTime": str(int(ct * 1000)),
                "uTime": str(int(ct * 1000 + 600000))}
    journal = [{"ts": "x", "epoch": T0, "config_version": "2026-11-29-r2.3", "tier": "Tier 2a",
                "inst": "SOL-USDT-SWAP", "side": "long", "entry": 100, "stop": 99, "bridge_rc": 0}]
    positions = [pos("SOL-USDT-SWAP", T0 + 60, 1.0),                         # 系统单（对上执行记录）
                 pos("SOXL-USDT-SWAP", T0 + 3600, -50.0, fee="-3", liq="-20"),  # 手动单
                 pos("BTC-USDT-SWAP", T0 - 86400, 2.0)]                       # 执行记录开始前：分不清，照旧算
    _export(tmp_path, "2026-11-30_060000", positions=positions, journal=journal, decisions=[_dec("a", "t", epoch=T0)],
            manifest={"config_version": "2026-11-29-r2.3", "exported_at_epoch": T0 + 86400})
    m = an.analyze(tmp_path, repo=None, now=T0 + 86400)
    assert m["positions_all"]["n"] == 2 and m["positions_all"]["realized"] == pytest.approx(3.0)
    mn = m["positions_manual"]
    assert mn["n"] == 1 and mn["realized"] == pytest.approx(-50.0) and mn["liq"] == pytest.approx(-20.0)
    text = an.render(m)
    assert "手动单" in text and "SOXL 1 笔 -50.00" in text and "强平罚金 -20.00" in text
