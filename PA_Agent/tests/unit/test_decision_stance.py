from __future__ import annotations

from pa_agent.ai.decision_stance import (
    build_decision_stance_guidance,
    normalize_stance,
    stance_label_zh,
)

_STANCES = ("conservative", "balanced", "aggressive", "extreme_aggressive")


def test_normalize_stance_defaults_unknown_to_conservative():
    assert normalize_stance(None) == "conservative"
    assert normalize_stance("") == "conservative"
    assert normalize_stance("均衡") == "balanced"
    assert normalize_stance("aggressive") == "aggressive"


def test_stance_guidance_conservative_is_baseline():
    text = build_decision_stance_guidance("conservative")
    assert "保守" in text
    assert "当前系统默认" in text


def test_stance_guidance_balanced_more_aggressive_than_conservative():
    conservative = build_decision_stance_guidance("conservative")
    balanced = build_decision_stance_guidance("balanced")
    assert "次优但可执行" in balanced
    assert "次优但可执行" not in conservative


def test_stance_guidance_aggressive_more_than_balanced():
    balanced = build_decision_stance_guidance("balanced")
    aggressive = build_decision_stance_guidance("aggressive")
    assert "≥30 且逻辑链完整" in aggressive
    assert "≥30 且逻辑链完整" not in balanced


def test_stance_guidance_extreme_aggressive_forces_trade():
    aggressive = build_decision_stance_guidance("aggressive")
    extreme = build_decision_stance_guidance("extreme_aggressive")
    assert normalize_stance("极度激进") == "extreme_aggressive"
    assert "强制产出交易" in extreme
    assert "禁止因犹豫而输出「不下单」" in extreme
    assert "强制产出交易" not in aggressive


def test_confidence_scale_shared_by_all_stances():
    # 统一标尺各档都有；旧的低分段锚点（2026-11-29 前）不得再出现
    for stance in _STANCES:
        text = build_decision_stance_guidance(stance)
        assert "trade_confidence 统一标尺" in text
        assert "60–80" in text
        for old_anchor in ("可低至 25–40", "40–59 或结构", "35–49 且入场", "30–44 且逻辑链"):
            assert old_anchor not in text


def test_extreme_aggressive_does_not_suppress_scores():
    extreme = build_decision_stance_guidance("extreme_aggressive")
    assert "因「强制产出」压分" in extreme


def test_rr_cap_text_matches_trade_metrics():
    # 提示词里「RR 超过多少程序才扩 stop」必须与代码常量一致，防止改了代码忘改提示词
    from pa_agent.util.trade_metrics import MAX_TP1_RISK_REWARD_RATIO

    text = build_decision_stance_guidance("extreme_aggressive")
    assert f"RR>{MAX_TP1_RISK_REWARD_RATIO:.1f}" in text
    assert "若 RR>1.0 程序会自动向外扩 stop" not in text


def test_cost_text_matches_trade_metrics():
    # 提示词里的盈利/亏损两侧成本比例必须与 trade_metrics 一致（2026-11-29 r2.4 起分两侧）
    from pa_agent.util.trade_metrics import COST_LOSS_PCT, COST_WIN_PCT

    text = build_decision_stance_guidance("extreme_aggressive")
    assert f"入场价×{COST_WIN_PCT:.2%}" in text
    assert f"入场价×{COST_LOSS_PCT:.2%}" in text


def test_stance_label_zh():
    assert stance_label_zh("balanced") == "均衡"
    assert stance_label_zh("extreme_aggressive") == "极度激进"
