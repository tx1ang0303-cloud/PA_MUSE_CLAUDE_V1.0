"""2026-11-29 r2.1：记录文件名、程序否决时保留模型原话、成本数字块、最小止损距离、1:1 浮点误判。"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import auto_trade_cycle as cycle
from pa_agent.ai.prompt_assembler import PromptAssembler
from pa_agent.ai.stage2_normalizer import _clear_decision_to_no_order
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.orchestrator.free_chat import _derive_record_id
from pa_agent.records.pending_writer import _build_basename
from pa_agent.util import trade_metrics as tm


def _frame(close: float) -> KlineFrame:
    bars = tuple(
        KlineBar(seq=i, ts_open=float(100 - i), open=close, high=close * 1.001,
                 low=close * 0.999, close=close, volume=1, closed=True)
        for i in range(1, 6)
    )
    n = len(bars)
    return KlineFrame(symbol="BTC", timeframe="5m", bars=bars,
                      indicators=IndicatorBundle(ema20=(close,) * n, atr14=(close * 0.002,) * n),
                      snapshot_ts_local_ms=1)


def test_record_basename_uses_minutes_not_month():
    ms = int(datetime(2026, 11, 28, 12, 37, 45, tzinfo=timezone.utc).timestamp() * 1000)
    rec = SimpleNamespace(meta=SimpleNamespace(timestamp_local_ms=ms, symbol="ETH", timeframe="5m"))
    local = datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone()
    name = _build_basename(rec)
    assert name == local.strftime("%Y-%m-%d_%H-%M-%S") + "_ETH_5m"
    assert f"_{local:%H}-{local:%M}-{local:%S}_" in name
    assert _derive_record_id(rec) == name   # free_chat 的记录编号必须与文件名一致


def test_no_order_keeps_model_confidence_reasoning():
    formula = "30 +结构10 +顺势5 +关键位10 +余量5 −转换期5 = 55；风险：区间偏窄"
    d = {"order_type": "限价单", "order_direction": "做空", "entry_price": 59337.3,
         "stop_loss_price": 59368.0, "take_profit_price": 59296.5, "take_profit_price_2": 59250.0,
         "trade_confidence": 55, "trade_confidence_reasoning": formula, "reasoning": "模型原文"}
    _clear_decision_to_no_order(d, reason="decision prices: trader equation fails")
    assert d["order_type"] == "不下单"
    assert d["trade_confidence"] == 55                  # 被放弃的候选方案得分保留
    assert d["trade_confidence_reasoning"].startswith("当前没有有效入场计划")
    assert formula in d["trade_confidence_reasoning"]
    assert d["model_trade_confidence_reasoning_before_no_order"] == formula
    # 再处理一次也不会把固定说法当成模型原话
    _clear_decision_to_no_order(d, reason="again")
    assert d["model_trade_confidence_reasoning_before_no_order"] == formula


def test_cost_guidance_block_has_concrete_numbers():
    text = PromptAssembler._render_cost_guidance(_frame(59337.0))
    assert "29.67" in text            # 盈利出场成本 = 59337 × 0.05%（r2.4 起分两侧）
    assert "53.4" in text             # 亏损出场成本 = 59337 × 0.09%
    assert "c赢≈0.17" in text and "c亏≈0.30" in text
    assert "至少 178" in text         # 最小止损 = 59337 × 0.3%
    assert "356" in text              # 两倍最小止损的示例
    assert PromptAssembler._render_cost_guidance(SimpleNamespace(bars=())) == ""


def test_min_stop_constant_matches_cycle():
    assert tm.MIN_STOP_DISTANCE_PCT == cycle.MIN_RISK_PCT


def test_tight_stop_rejected_with_clear_reason(monkeypatch):
    # r2 上线后 Muse 发回的 BTC 那单：止损 30.7（入场价的 0.05%），成本 59.3
    monkeypatch.setenv(tm.EQUATION_COSTS_ENV, "1")
    plan = {"order_type": "限价单", "order_direction": "做空", "entry_price": 59337.3,
            "stop_loss_price": 59368.0, "take_profit_price": 59296.5,
            "take_profit_price_2": 59250.0, "estimated_win_rate": 53}
    errors = tm.validate_order_trade_metrics(plan, apply_rr_cap_adjustment=False)
    assert errors and errors[0].startswith("decision prices: stop distance 0.05%")
    assert "1.7R" in errors[0]        # 亏损成本 0.09% ÷ 止损 0.052%（r2.4 前按 0.1% 是 1.9R）


def test_tight_stop_not_checked_without_costs_flag(monkeypatch):
    monkeypatch.delenv(tm.EQUATION_COSTS_ENV, raising=False)
    plan = {"order_type": "限价单", "order_direction": "做空", "entry_price": 59337.3,
            "stop_loss_price": 59368.0, "take_profit_price": 59296.5,
            "take_profit_price_2": 59250.0, "estimated_win_rate": 53}
    errors = tm.validate_order_trade_metrics(plan, apply_rr_cap_adjustment=False)
    assert not any("stop distance" in e for e in errors)


def test_exact_one_to_one_not_reported_below_minimum(monkeypatch):
    # 1.1/1.0/1.2 的盈亏比按浮点算是 0.9999999999999978，原来会误报“1.00:1 低于最低 1.00:1”
    monkeypatch.delenv(tm.EQUATION_COSTS_ENV, raising=False)
    plan = {"order_type": "限价单", "order_direction": "做多", "entry_price": 1.1,
            "stop_loss_price": 1.0, "take_profit_price": 1.2, "take_profit_price_2": 1.3,
            "estimated_win_rate": 60}
    errors = tm.validate_order_trade_metrics(plan, apply_rr_cap_adjustment=False)
    assert not any("below minimum" in e for e in errors)


def test_config_version_format():
    # 版本号每次发版都会变，这里只检查格式：日期-r主版本[.次版本]
    import re
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-r\d+(\.\d+)*", cycle.CONFIG_VERSION)
