"""okx-demo-setup 顶层测试的公共设置（2026-11-29 审查新增）。

- 先导入 pa_headless_run：它会注入 PyQt6 空壳（pa_agent.util 的 __init__ 会导入 Qt 事件总线），
  并把 PA_Agent 加进 sys.path；
- 用空壳替换 trade_guard：测试绝不触碰真实的 OKX 查询、撤单、平仓；
- 把仓库根目录加进 sys.path，便于导入 auto_trade_cycle 等顶层脚本。

运行（仓库根目录）：.venv-pa/bin/python -m pytest -q tests
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# r3.2.3：防护代码的状态目录指到临时目录——测试在 VM 上跑时绝不能读到真实的熔断取消开关、区间状态
# （r3.2.2 部署时 test_breaker_status... 读到了当天有效的 ops/breaker_override.json，挂了 1 个）
import os  # noqa: E402
import tempfile  # noqa: E402
os.environ["PA_GUARD_BASE"] = tempfile.mkdtemp(prefix="pa_guard_test_")
# r3.8：候选池缓存也指到临时目录（VM 上的 instruments_meta.json 会让标的池多出候选，按核心池写的测试就挂了）
os.environ["PA_UNIVERSE_FILE"] = os.path.join(os.environ["PA_GUARD_BASE"], "instruments_meta.json")
# r3.13：动态额度账本也指到临时目录（测试不读 / 不写 VM 的真实 quota_ledger.json）
os.environ["PA_QUOTA_FILE"] = os.path.join(os.environ["PA_GUARD_BASE"], "quota_ledger.json")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pa_headless_run  # noqa: E402,F401  副作用：PyQt6 空壳 + PA_Agent 进 sys.path


def _not_stubbed(name):
    def _fail(*args, **kwargs):
        raise AssertionError(f"测试调用了未打桩的 trade_guard.{name}")
    return _fail


_trade_guard_stub = types.ModuleType("trade_guard")
for _name in (
    "open_orders", "live_price", "close_position_market", "cancel_stale_orders",
    "reconcile_algos", "move_sl_to_breakeven", "protect_profits", "close_stale_positions", "protect_manual_positions", "extend_runner",
    "attach_missing_oco", "breaker_tripped", "recent_losing_closes", "position_owner", "mark_owned", "breaker_status", "mark_mixed", "is_system_order", "_ours_algo",
):
    setattr(_trade_guard_stub, _name, _not_stubbed(_name))
_trade_guard_stub.daily_realized_pnl = lambda inst_ids: 0.0   # r3.10：周期测试默认今天系统单没亏（“每天上限”要用）
sys.modules["trade_guard"] = _trade_guard_stub

# 下面 4 个是独立检查脚本（模块顶层直接执行检查并 sys.exit），不是 pytest 测试，不收集：
# 被收集时 sys.exit 会让整个 pytest 报错，部署关卡就永远过不去；
# 其中 test_us_session.py 还会调用真实的 get_selection()，美股时段运行会请求 OKX 并改写当天的选标缓存。
# 需要时在 VM 上手动运行：.venv-pa/bin/python tests/test_xxx.py（建议在休市时段）
collect_ignore = [
    "test_tier2_neutral.py",
    "test_trend_filter.py",
    "test_us_session.py",
    "test_weekend_crypto.py",
]


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_history_network(monkeypatch, tmp_path):
    """r3.2：market_history（三年日线 / 周线）在测试里绝不联网、不写仓库目录：拉取一律失败，缓存放临时目录。"""
    import market_history

    def _offline(url, timeout=15.0):
        raise RuntimeError("测试里不联网")
    monkeypatch.setattr(market_history, "_get_json", _offline)
    monkeypatch.setattr(market_history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(market_history, "_MEM", {})


@pytest.fixture(autouse=True)
def _reset_dynamic_quota():
    """r3.13：每个测试前把动态总额度 _DYN_* 重置回基础值，避免某个测试调了 refresh_quota 后污染别的测试
    （定仓测试按基础 500 算，安全锁读的是基础常量——这俩不受影响；受影响的是 total_margin()/day_risk_limit()）。"""
    import sys as _sys
    c = _sys.modules.get("auto_trade_cycle")
    if c is not None:
        c._DYN_TOTAL_MARGIN = c.MAX_TOTAL_MARGIN
        c._DYN_DAY_RISK = c.MAX_DAY_RISK_USDT
        try:   # refresh_quota 还会改 trade_guard（空壳）的熔断线，一并还原，免得污染后续读它的测试
            c.trade_guard.DAILY_LOSS_LIMIT = c.MAX_DAY_RISK_USDT
        except Exception:
            pass
    yield
