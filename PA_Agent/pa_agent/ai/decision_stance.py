"""Trading decision stance profiles for Stage 2 prompt injection."""
from __future__ import annotations

from typing import Literal

DecisionStance = Literal["conservative", "balanced", "aggressive", "extreme_aggressive"]

STANCE_LABELS_ZH: dict[str, str] = {
    "conservative": "保守",
    "balanced": "均衡",
    "aggressive": "激进",
    "extreme_aggressive": "极度激进",
}

_STANCE_ALIASES: dict[str, DecisionStance] = {
    "conservative": "conservative",
    "保守": "conservative",
    "balanced": "balanced",
    "均衡": "balanced",
    "aggressive": "aggressive",
    "激进": "aggressive",
    "extreme_aggressive": "extreme_aggressive",
    "extreme": "extreme_aggressive",
    "极度激进": "extreme_aggressive",
}


def normalize_stance(value: str | None) -> DecisionStance:
    """Coerce settings/UI value to a known stance id."""
    if not value:
        return "conservative"
    key = str(value).strip().lower()
    if key in _STANCE_ALIASES:
        return _STANCE_ALIASES[key]
    raw = str(value).strip()
    if raw in _STANCE_ALIASES:
        return _STANCE_ALIASES[raw]
    return "conservative"


def stance_label_zh(stance: str | None) -> str:
    """Return Chinese label for UI."""
    return STANCE_LABELS_ZH.get(normalize_stance(stance), "保守")


# trade_confidence 统一标尺（各档通用）。档位只决定「多少分可以下单」，不改变打分方式。
# 2026-11-29：原文各档把信心写死在 25–59 的低分段（极度激进「可低至 25–40」等），
# 模型照着打分，trade 信号平均 43、只有 6% 到 50（见 信心分布记录.csv）。
# 按本算法满分 80；改 Tier 门槛（auto_trade_cycle.MIN_CONFIDENCE 等）时请一起复核分段含义。
_CONFIDENCE_SCALE = (
    "trade_confidence 统一标尺（各档通用；档位只决定多少分可以下单，不改变打分方式）：\n"
    "- **含义**：衡量本下单方案按成交后计的质量与把握（0–100 整数，本算法最高 80）。"
    "它不等于 estimated_win_rate：胜率 46%、RR 2.0 且顺势的方案，"
    "信心应高于胜率 52%、RR 1.0 的边际方案。\n"
    "- **算法**：基础 30 分，按下列各项加减：\n"
    "  ① 结构清晰 +10：所处结构（趋势/通道/区间）判断无歧义，"
    "entry/stop 锚定在明确的波段点或边界；多空结构冲突、突破成败未定或可两解 → +0。\n"
    "  ② 顺势 +10：方向与 §2.4 Always In 一致且明确，且不逆 HTF/长程背景；"
    "弱 AIL/AIS、neutral 仅顺 §2.4 一侧、或逆长程背景 → +5；逆 Always In → +0。\n"
    "  ③ 关键位 +10：entry 在区间/通道边界、强支撑阻力或 EMA 回撤位；"
    "区间中部、或在区间上三分之一做多 / 下三分之一做空 → +0。\n"
    "  ④ 方程余量：用最终写入 decision 的三价与 estimated_win_rate，扣除往返成本后计算。"
    "先算 c赢 = 盈利成本 ÷ 止损距离、c亏 = 亏损成本 ÷ 止损距离（盈利成本 = 入场价×0.05%、"
    "亏损成本 = 入场价×0.09%，具体数字直接用「本标的成本与最小止损」块，单位 R），"
    "再算 E = 胜率×(RR − c赢) − 败率×(1 + c亏)。"
    "E≥0.3 → +10；0.1≤E<0.3 → +5；E<0.1（边际通过）→ −5。"
    "胜率低于 50% 但 RR 足够大时 E 仍可很高，不得仅因胜率<50% 判为边际。\n"
    "  ⑤ 信号棒：已收盘的顺向信号棒，合格 +5、强 +10；"
    "§9.0P 计划型限价 / 无信号棒 +0（不扣分）。\n"
    "  ⑥ 状态转换：transition_risk=medium −5，high −10。\n"
    "- **不另扣分**：区间中部、逆长程、边际通过、K1 弱棒等已计入上面各项，不得重复扣分；"
    "「限价可能不成交 / 价格尚未到位」不扣分（不成交没有亏损）；"
    "档位本身（含极度激进的强制产出）不加减分。\n"
    "- **校验**：①–④ 全部满足的强信号应落在 60–80（含转换期扣分也不低于 60），"
    "**不得**出于谨慎惯性压低；弱信号 / 结构歧义 / 多项瑕疵叠加才落在 30–49。\n"
    "- **trade_confidence_reasoning** 先写算式再写主要风险，例如"
    "「30 +结构10 +顺势5 +关键位10 +余量10 −转换期5 = 60；风险：上方 1.5R 处有前高」。\n"
    "- **不下单时**：按被放弃的最佳候选方案同标尺打分（完全没有候选方案时填 0），"
    "**禁止**用该分数表达对观望决定本身的把握（如「观望把握较高」给高分）。\n"
)


def build_decision_stance_guidance(stance: str | None) -> str:
    """Return Stage-2-only guidance block for the current trading stance."""
    normalized = normalize_stance(stance)
    label = stance_label_zh(normalized)

    common_rules = (
        "通用约束（各档都必须遵守）：\n"
        "- 仍必须完整输出 decision_trace，按 §9–§11、§14 走适用节点，不得伪造 trace。\n"
        "- 节点 10.3 须基于已拟定的 entry/stop/target 做数值判断；禁止无止损、无目标。\n"
        "- **定价**：先定结构 entry/TP1/TP2，再定结构 stop；RR≥1.0。"
        # 「RR>2.0 才扩 stop」须与 pa_agent/util/trade_metrics.py 的
        # MAX_TP1_RISK_REWARD_RATIO 一致（2026-11-28 已从 1.0 改为 2.0，原提示词未同步）。
        "RR 在 1.0–2.0 之间时保持结构 stop 原样，不要自行向外扩；"
        "仅当 TP1 的 RR>2.0 时，程序会把 stop 向外扩到 RR=2.0（保持 TP 不变）。"
        "RR<1.0 时收紧 stop 或调整 entry，禁止向外扩 stop。禁止缩小 TP 凑 RR。"
        # 「0.3%」须与 auto_trade_cycle.py 的 MIN_RISK_PCT 一致（顶层 tests/ 有测试检查）。
        "entry 到 stop 的距离须 ≥ 入场价的 0.3%，更近的止损程序不会执行（往返成本会吃掉大半个 R）。\n"
        "- **突破单不可行时尝试限价单**：无合格突破锚点/信号已失效时，若结构位可挂限价且 "
        "10.3 方程可通过（期望为正），应输出限价单而非默认观望。\n"
        "- **§9.0 / §9.0P 计划型限价**：宽通道/区间/通道靠边界、或顺势回撤到结构位时，"
        "无已收盘信号棒 → §9.0=否，**必须**评估 §9.0P；"
        "§9.0P=是 时可输出限价单，signal_bar.quality 可为 weak/invalid。\n"
        "- **direction=neutral 约束**：neutral 时 §9.0P **仅允许顺 §2.4**（AIL→只做多侧，"
        "AIS→只做空侧；§2.4=否→默认 wait）；禁止上下边界双向刮头皮。\n"
        "- **方案连续性**：若上一轮可执行方案**未失效**，默认 wait；"
        "同结构位 N 根内禁止反手（详见阶段二「方案连续性」块）。\n"
        "- **计划型限价 K1 对照**：只看 entry 相对 K1.close 方向；影线触及 entry 不算失效。\n"
        "- 完成 10.3 后必须在 decision 中填写 estimated_win_rate（0–100）与 estimated_win_rate_reasoning；"
        "order_type=不下单 时 estimated_win_rate 必须为 null。\n"
        "- **decision 与 trace/terminal 必须一致**："
        "decision_trace 中 10.3=否、terminal.outcome 为 wait/reject、或 §14 判「是」时，"
        "decision.order_type **必须**为「不下单」，"
        "entry/stop/target/order_direction/entry_basis_* 全部为 null，"
        "**禁止**一边写突破单/限价单价格一边在 trace 里判方程不通过。\n"
        "- 有下单 → terminal.outcome=trade；不下单 → outcome=wait 或 reject。\n"
        "- 触犯 §14 硬性禁止项时，各档均须 order_type=不下单，"
        "并在 reasoning 明确写出触犯的条款。\n"
    )

    if normalized == "conservative":
        profile = (
            "【保守】= 当前系统默认裁定标准（与改版前一致）。\n"
            "- §9 入场：优先典型、清晰、收盘确认的一类信号；次优/模糊 setup 默认继续等待。\n"
            "- **§9.0P 计划型限价（边界例外）**：宽通道/区间/通道靠边界时，"
            "即使 direction=neutral、K1 为 doji/弱棒/无信号棒，仍应先评估 §9.0P 边界限价三价；"
            "中部位置或无结构锚点时才默认 wait。\n"
            "- §10：止损必须明确且不过大；10.3 交易者方程边际情况倾向判「否」。"
            "RR 须 ≥1.0 且方程通过。\n"
            "- §14：从严扫描；有疑虑即不下单。\n"
            "- trade_confidence（统一标尺）：<50 或结构存在明显歧义时，优先 order_type=不下单；"
            "50–59 仅在 setup 典型、无歧义时下单；≥60 按决策树正常执行。\n"
            "- 交易区间/通道 **中部**、方向中性、信号棒质量一般时，默认观望；"
            "靠近支撑/阻力/通道边界时不在此列。\n"
        )
    elif normalized == "balanced":
        profile = (
            "【均衡】= 在遵守决策树的前提下，比【保守】更愿意执行交易；"
            "**背景与周期优先于独立信号棒**。\n"
            "- §9.0P 计划型限价（**默认路径**）：当 cycle_position 为 broad_channel / "
            "trading_range / normal_channel / trending_tr，且 gate_result=proceed——"
            "**即使无强信号棒**，§9.0=否 后 **必须**写 §9.0P 并尝试背景限价三价。\n"
            "- §9.0P=是 时：signal_bar.bar=null、quality=invalid/weak；entry_bar pending；"
            "**禁止**只在 watch_points 写方案而不填 decision 三价。\n"
            "- §9 入场：除典型信号外，若结构与阶段一 direction/cycle_position 一致，"
            "允许「次优但可执行」的二类 setup（须在 reason 中写明为何仍值得做）。\n"
            "- 宽通道/区间边界：优先限价单路径；weak/invalid 信号棒或无信号棒配合 "
            "tr_boundary/L1/H1 等 pattern 仍可下单，须在 §9/reasoning 说明接受的瑕疵。\n"
            "- §10：10.3 边际可通过时，若方程为正且结构清晰，可判「是」；"
            "须在 trade_confidence_reasoning 写明假设。\n"
            "- §14：仅明确触犯才不下单；不要因「不够完美」单独放弃。\n"
            "- trade_confidence（统一标尺）：≥40 且入场逻辑完整即可给出下单方案；"
            "低于 50 时在 reasoning 说明风险克制。\n"
            "- 顺势通道/尖峰延续、区间边界反弹：方向与周期一致时可优先考虑限价单，而非默认等待。\n"
        )
    elif normalized == "aggressive":
        profile = (
            "【激进】= 在遵守决策树的前提下，比【均衡】更愿意执行交易。\n"
            "- §9 入场：结构方向一致时，可接受更早、更不完美的入场触发；"
            "须在 reason 说明接受的瑕疵与失效条件。\n"
            "- §10：10.3 在 entry/stop/target 已明确时，若方程略偏边际但方向与周期位置一致，"
            "可判「是」；须在 reasoning 强调风险克制。\n"
            "- §14：仅硬性禁止项触发不下单；不要因为「理想目标位更远」而放弃可执行方案。\n"
            "- trade_confidence（统一标尺）：≥30 且逻辑链完整即可输出具体下单类型；"
            "低于 50 时用 watch_points / invalidation_condition 补足不确定性。\n"
            "- 趋势延续、突破回踩、区间边界：只要阶段一 gate_result=proceed，"
            "应主动寻找可下单方案，而不是先找理由观望。\n"
        )
    else:
        profile = (
            "【极度激进】= 强制产出交易；在 **10.3 可通过且未触犯 §14** 时，"
            "必须给出具体进场方案，禁止因犹豫而输出「不下单」。\n"
            "- **拟下单路径**（仅当 10.3 判「是」且 terminal.outcome=trade 时生效）："
            "order_type 为「限价单」「突破单」「市价单」之一，"
            "order_direction 为「做多」或「做空」，"
            "entry/stop/target 为有效数值。\n"
            "- **不下单路径**（10.3=否、方程不达标、或 §14=是）："
            "order_type=「不下单」，所有价格字段为 null；"
            "terminal.outcome=reject 或 wait；"
            "若主因是方程不通过，terminal.node_id 建议为 10.3。\n"
            "- **强制选定方向**（仅拟下单时）：综合阶段一、HTF 与最近 K 线，"
            "在多空之间选一个更优方向；neutral 时只能选 §2.4 Always In 一侧"
            "（§2.4 非 Always In → 走不下单路径，程序校验同样会拦）。\n"
            "- §9：信号不完美也可判「是」，但须在 reason 写明接受的瑕疵。\n"
            "- §10.3：突破单须先用依据 K 的极值±1跳动写出 entry，再写 stop/target，用这三价做检验；"
            "RR 须 ≥1.0 且胜率×(回报−盈利成本)>败率×(风险+亏损成本)（盈利成本 = 入场价×0.05%，亏损成本 = 入场价×0.09%），"
            "否则**必须**判「否」并走不下单路径，"
            "不得保留具体下单价格；trace 中的风险/回报数字须与 decision 三价一致。\n"
            "- 突破单不可行时，优先评估限价单结构位方案，方程通过即可下单。\n"
            "- 可在 10.3 通过时合理估算胜率（约 45–55%），"
            "边际通过须在 trade_confidence_reasoning 说明。\n"
            "- trade_confidence（统一标尺）：本档是否下单只看 10.3 与 §14，不设分数下限；"
            "分数照标尺如实给出，**禁止**因「强制产出」压分——"
            "①–④ 全满足的强信号照常给 60–80。\n"
        )

    return (
        f"## 交易倾向（当前：{label} / {normalized}）\n\n"
        f"{common_rules}\n"
        f"{_CONFIDENCE_SCALE}\n"
        f"{profile}\n"
        "请在 decision.reasoning 中体现本档位如何影响最终裁定；"
        "trade_confidence 一律按上方统一标尺打分，档位不改变分数。"
    )
