"""2026-11-29 r2.3：风险参数锁。

自动审查只能提出改动；下面「锁定」的参数（保证金、额度、杠杆、熔断、对冲、Tier 2b 实盘、交易时段、
标的池……）要改，必须用户明确批准，批准后由 Claude 同时改代码和这里的锁定值，并在提交说明里写明批准内容。
「可调范围」里的参数也只能在范围内改，下限等于当前值的项只许收紧（往更保守的方向）。
deploy.sh 部署时会跑这个测试：参数被意外改动，测试失败，部署自动回滚。
"""
from __future__ import annotations

import ast
from pathlib import Path

import auto_trade_cycle as cycle
from pa_agent.util import trade_metrics as tm

ROOT = Path(__file__).resolve().parents[1]


def _consts(name: str) -> dict:
    """解析模块顶层的字面量赋值（不导入：conftest 用空壳替换了 trade_guard）。"""
    tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


LOCKED_CYCLE = {
    "MAX_TOTAL_MARGIN": 300.0,
    "TIER2_MARGIN_FACTOR": 0.5,
    "MAX_SLOTS": 3,
    "ALLOW_HEDGE": False,
    "TIER2B_MODE": "shadow",
    "TIER2B_MAX_DIST": 0.005,
    "CRYPTO_ALL_DAY": True,
    "TIMEFRAME_STOCKS": "15m",
    "TIMEFRAME_CRYPTO": "15m",
}
LOCKED_GUARD = {"DAILY_LOSS_LIMIT": 60.0, "STALE_MINUTES": 120, "MAX_DEV": 0.02, "TIME_STOP_HOURS": 8}
LOCKED_BRIDGE = {"FULL_LEVERAGE_MIN_CONFIDENCE": 101,
                 # r3.2（用户 2026-11-30 定“杠杆还是最高50倍，其他的倍数也适当加大”）：档位与强平距离保护
                 "LONG_LEV_TIERS": ((0.003, 50), (0.01, 25), (0.02, 15), (0.035, 10), (1.0, 5)),
                 "SHORT_LEV_TIERS": ((0.003, 50), (0.01, 12), (0.02, 8), (0.035, 5), (1.0, 3)),
                 "LIQ_STOP_MULTIPLE": 3, "LIQ_MMR_ALLOWANCE": 0.01}
LOCKED_STOCKS = ["SOXL", "TQQQ", "NVDA", "TSLA", "PLTR", "MSTR", "COIN", "QQQ"]
LOCKED_CRYPTO_FIXED = ("BTC", "ETH", "SOL")   # 防护的基础集合（r2.4 起分析按波动从币池轮换）
LOCKED_CRYPTO_POOL = ["ETH", "LINK", "BTC", "SOL", "XRP", "AVAX", "DOGE", "BNB"]
# r2.4（用户 2026-11-29 批准「1和2都修改」）：止盈限价挂单、币按波动轮换
LOCKED_R24 = {"CRYPTO_ROTATE": True, "CRYPTO_SLOTS": 3,
              # r2.6（用户 2026-11-29 定“不做影子模式，直接上线”）：信号来源规则引擎，半仓起步。
              # 改信号来源、改仓位比例、改追单/有效期都需要用户批准
              "SIGNAL_SOURCE": "rules", "RULES_MARGIN_FACTOR": 0.5, "RULES_EARLY_MARGIN_FACTOR": 0.25, "RULES_FAST_MARGIN_FACTOR": 0.25, "RULES_USE_TRIGGER_ORDERS": True,
              "RULES_TRIGGER_MINUTES": 30, "RULES_MAX_CHASE_R": 0.3}
LOCKED_BRIDGE_R24 = {"TP_LIMIT_ORDERS": True}
LOCKED_MARGINS = {"cap": 150.0, "long_margin": 100.0, "short_margin": 50.0}

# 自动迭代可调范围（闭区间）
TUNABLE = {
    "MIN_CONFIDENCE": (60, 70),             # 只许调高
    "TIER2_MIN_CONFIDENCE": (50, 60),       # 只许调高（调到 60 等于关掉半仓档）
    "MIN_RISK_PCT": (0.003, 0.006),         # 只许调大
    "PA_SKIP_ATR_PCT": (0.0010, 0.0030),    # 只影响 token 和分析次数，可上可下
}
COST_RANGE = (0.0007, 0.0015)               # 亏损侧成本 COST_LOSS_PCT（= ROUND_TRIP_COST_PCT）：按实测校准
WIN_COST_RANGE = (0.0004, 0.0010)           # 盈利侧成本 COST_WIN_PCT：按实测校准


def test_locked_cycle_parameters():
    for k, v in LOCKED_CYCLE.items():
        assert getattr(cycle, k) == v, f"{k} 是锁定参数，改动需要用户批准"


def test_locked_leverage_bounds():
    # 一行赋两个值（LONG_MAX_LEVER, LONG_MIN_LEVER = 50, 3）读不进 _consts，直接导入桥接模块核对
    import pa_agent_bridge_live_soxl as bridge
    assert (bridge.LONG_MAX_LEVER, bridge.LONG_MIN_LEVER, bridge.SHORT_MAX_LEVER, bridge.SHORT_MIN_LEVER) == (50, 3, 50, 2)


def test_locked_guard_and_bridge_parameters():
    guard, bridge = _consts("trade_guard.py"), _consts("pa_agent_bridge_live_soxl.py")
    for k, v in LOCKED_GUARD.items():
        assert guard.get(k) == v, f"trade_guard.{k} 是锁定参数，改动需要用户批准"
    for k, v in {**LOCKED_BRIDGE, **LOCKED_BRIDGE_R24}.items():
        assert bridge.get(k) == v, f"桥接 {k} 是锁定参数，改动需要用户批准"


def test_locked_pool_and_margins(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")   # 不往 VM 的真实日志里写
    assert [s["symbol"] for s in cycle.POOL_STOCKS] == LOCKED_STOCKS
    for s in cycle.POOL:
        for k, v in LOCKED_MARGINS.items():
            assert s[k] == v, f"{s['symbol']} 的 {k} 是锁定参数，改动需要用户批准"
    assert [s["symbol"] for s in cycle.get_selection("crypto")] == list(LOCKED_CRYPTO_FIXED)
    assert [s["symbol"] for s in cycle.POOL_CRYPTO] == LOCKED_CRYPTO_POOL
    for k, v in LOCKED_R24.items():
        assert getattr(cycle, k) == v, f"{k} 是锁定参数，改动需要用户批准"


# r2.7（用户 2026-11-29 定“币和股票分开系统”，两套都选均衡档、股票收盘前平仓、额度共用）
LOCKED_MARKET_RULES = {
    "crypto": {"stance": "均衡", "timeframe": "1h", "early_timeframe": "15m", "trend_timeframe": None},
    "stocks": {"stance": "均衡", "timeframe": "15m", "early_timeframe": None, "trend_timeframe": "1d"},
    # r2.8（用户 2026-11-30 定“符合条件的 15 分钟也可以下单”）
    "crypto15": {"stance": "均衡", "timeframe": "15m", "early_timeframe": None, "trend_timeframe": None,
                 "tier": "15m"},
}


def test_locked_market_rules():
    for market, want in LOCKED_MARKET_RULES.items():
        for k, v in want.items():
            assert cycle.MARKET_RULES[market][k] == v, f"{market}.{k} 是锁定参数，改动需要用户批准"
    assert (cycle.STOCK_NO_NEW_BEFORE_CLOSE_MIN, cycle.STOCK_FLAT_BEFORE_CLOSE_MIN) == (60, 15)


def test_tunable_parameters_within_bounds():
    for k, (lo, hi) in TUNABLE.items():
        assert lo <= getattr(cycle, k) <= hi, f"{k}={getattr(cycle, k)} 超出自动迭代范围 [{lo}, {hi}]"
    assert cycle.TIER2_MIN_CONFIDENCE <= cycle.MIN_CONFIDENCE
    assert cycle.TIER2B_SYNTH_CONFIDENCE >= cycle.TIER2_MIN_CONFIDENCE
    assert COST_RANGE[0] <= tm.ROUND_TRIP_COST_PCT <= COST_RANGE[1]
    assert tm.ROUND_TRIP_COST_PCT == tm.COST_LOSS_PCT
    assert WIN_COST_RANGE[0] <= tm.COST_WIN_PCT <= WIN_COST_RANGE[1]
    assert tm.COST_WIN_PCT <= tm.COST_LOSS_PCT
    assert tm.MIN_STOP_DISTANCE_PCT == cycle.MIN_RISK_PCT


# r3.0（用户 2026-11-30 定“r3.0 按你的意思修改”）：股票合约区间系统——四分之一仓、最多 3 个标的、
# 只在正股不交易的时段（盘前 04:00 到盘后 20:00 美东之外）、离正股开始交易 60 分钟停挂新单、15 分钟平仓
LOCKED_R30_CYCLE = {"RANGE_MARGIN_FACTOR": 0.25, "RANGE_MAX_SYMBOLS": 3,
                    "RANGE_REPRICE_FRAC": 0.1, "RANGE_REFRESH_TIMEOUT_MIN": 30,
                    # r3.1（用户 2026-11-30 定“用户选了一个标的自行操作，系统就不再做这个标的”）
                    "MANUAL_COOLDOWN_MIN": 30,
                    # r3.2（用户 2026-11-30 定“币也是上限3个”，股票同样）：顺势 + 区间合计
                    "MAX_SYMBOLS_PER_MARKET": 3,
                    "RANGE_NO_NEW_BEFORE_MIN": 60, "RANGE_FLAT_BEFORE_MIN": 15,
                    "RANGE_UNDERLYING_START": (4, 0), "RANGE_UNDERLYING_END": (20, 0),
                    "RANGE_UNDERLYING_END_EARLY": (17, 0), "RANGE_COOLDOWN_HOURS": 2,
                    "RANGE_TIMEFRAME": "5m", "RANGE_TIER_LABEL": "股-区间",
                    # r3.1（用户 2026-11-30 定“直接做到r3.1”）：币也跑区间系统（24 小时）
                    "RANGE_CRYPTO_TIER_LABEL": "币-区间"}
LOCKED_R30_ENGINE = {"RANGE_LOOKBACK": 100, "RANGE_MIN_TOUCHES": 2, "RANGE_EDGE_ZONE": 0.25,
                     "RANGE_TOUCH_GAP": 3, "RANGE_MIN_HEIGHT_ATR": 2.0, "RANGE_ENTRY_INSET": 0.15,
                     "RANGE_STOP_BUFFER": 0.20, "RANGE_TF": "5m",
                     # r3.1（用户 2026-11-30 定“把成交量先加上”）：放量冲边不接
                     "RANGE_PUSH_VOLUME_RATIO": 2.0, "VOLUME_AVG_BARS": 20}


def test_locked_range_system():
    # 区间系统的开关可以随时关（False 是更保守的方向，紧急停不必改锁）；打开它是用户 2026-11-30 批准的状态
    assert cycle.RANGE_ENABLED in (True, False) and cycle.RANGE_CRYPTO_ENABLED in (True, False)
    for k, v in LOCKED_R30_CYCLE.items():
        assert getattr(cycle, k) == v, f"{k} 是锁定参数，改动需要用户批准"
    engine = _consts("brooks_rules.py")
    for k, v in LOCKED_R30_ENGINE.items():
        assert engine.get(k) == v, f"brooks_rules.{k} 是锁定参数，改动需要用户批准"
