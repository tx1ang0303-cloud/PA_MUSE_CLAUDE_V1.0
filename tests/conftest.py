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
os.environ["PA_QUOTA_FILE"] = os.path.join(os.environ["PA_QUOTA_FILE"] if "PA_QUOTA_FILE" in os.environ else os.path.join(os.environ["PA_GUARD_BASE"], "quota_ledger.json"))
# r5.0：旧版回归测试默认在 legacy 配置下运行；r5.0 默认行为由 test_macro_trend_3r_profile 专项验证
os.environ.setdefault("PA_ENTRY_PROFILE", "legacy")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pa_headless_run  # noqa: E402,F401  副作用：PyQt6 空壳 + PA_Agent 进 sys.path


def _not_stubbed(name):
    def _fail(*args, **kwargs):
        raise AssertionError(f"测试调用了未打桩的 trade_guard.{name}")
    return _fail


_trade_guard_stub = types.ModuleType("trade_guard")
_trade_guard_stub.manual_protection_pending = lambda inst: False
_trade_guard_stub.open_positions = lambda inst: []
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
    "test_trend_filter.py",
    "test_us_session.py",
    "test_weekend_crypto.py",
]


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_crypto_switch(monkeypatch):
    """保留历史用例的币种开启口径。V6 专项独立覆盖缺省暂停与显式开关。"""
    monkeypatch.setenv("PA_CRYPTO_ENABLED", "true")


@pytest.fixture(autouse=True)
def _isolate_entry_events(monkeypatch, tmp_path):
    import rule_entry_trace
    monkeypatch.setattr(rule_entry_trace, "log_path", lambda: tmp_path / "rule_entry_events.jsonl")


@pytest.fixture(autouse=True)
def _no_history_network(monkeypatch, tmp_path):
    """r3.2：market_history（三年日线 / 周线）在测试里绝不联网、不写仓库目录：拉取一律失败，缓存放临时目录。"""
    import market_history

    def _offline(url, timeout=15.0):
        raise RuntimeError("测试里不联网")
    monkeypatch.setattr(market_history, "_get_json", _offline)
    monkeypatch.setattr(market_history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(market_history, "_MEM", {})


@pytest.fixture
def verified_trigger(monkeypatch):
    """提供真实 OKX 形状的已触发 / 已撤父单和开仓子单，不从净仓猜成交。"""
    import auto_trade_cycle as c
    def provide(inst, algo_id, side, filled, when):
        parent = {"instId": inst, "algoId": algo_id, "ordType": "trigger", "posSide": side,
                  "state": "effective" if filled else "canceled", "ordId": "child" if filled else ""}
        order = {"instId": inst, "ordId": "child", "posSide": side, "side": "buy" if side == "long" else "sell",
                 "state": "filled", "accFillSz": str(filled), "cTime": str(when - 1), "fillTime": str(when)}
        monkeypatch.setattr(c, "_trigger_algo_row", lambda i, a: parent if (inst, algo_id) == (i, a) else None)
        fill = {"instId": inst, "ordId": "child", "tradeId": "child-fill", "posSide": side,
                "side": order["side"], "fillTime": str(when), "fillSz": str(filled)}
        rows = {("swap", "get"): [order], ("swap", "fills"): [fill] if filled else []}
        monkeypatch.setattr(c, "okx_json", lambda *a: rows.get(a[:2], []))
        monkeypatch.setattr(c.trade_guard, "mark_owned", lambda *args: None)
    return provide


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
        try:   # r3.20.1：SYSTEM_POS_INSTS 是模块级全局（manual_busy_insts 会 .add、线上每轮 clear），测试间不清会泄漏，
            c.SYSTEM_POS_INSTS.clear()   # 让相关组误拦同组标的
        except Exception:
            pass
    yield


@pytest.fixture(autouse=True)
def _isolate_cycle_files(monkeypatch, tmp_path):
    """r3.20.1（修 r3.20 部署失败）：auto_trade_cycle.BASE 写死为 /home/hatch/...，RANGE_STATE_FILE / RULES_PENDING_FILE
    是模块导入时就按它算死的真实路径；VM 上跑 pytest 时 _load_range / _load_pending 会读到实盘的区间 / 待触发状态
    （r3.13 同一类「部署测试读真实区间状态」的 bug）。每个测试把这两个文件重定向到临时目录，防止读到实盘状态——
    实盘有 TQQQ 区间单时，相关组规则会误拦同组的 SOXL，让 test_register_expiry 在原生 pytest 上失败、部署回滚。
    （Pyodide 里这些真实路径不存在、读空，所以本机测门发现不了，必须在这里隔离；已用 repro 反证过。）"""
    import sys as _sys
    c = _sys.modules.get("auto_trade_cycle")
    if c is not None:
        monkeypatch.setattr(c, "RANGE_STATE_FILE", tmp_path / "range_state.json", raising=False)
        monkeypatch.setattr(c, "RULES_PENDING_FILE", tmp_path / "rules_pending.json", raising=False)
        # 条件单私有查询在测试中绝不能读取实际账户资料或访问交易所。各用例显式提供父单和子单。
        monkeypatch.setattr(c, "_trigger_algo_row", lambda inst, algo_id: None, raising=False)
        monkeypatch.setattr(c, "_trigger_algo_detail", lambda *args, **kwargs: None, raising=False)
        # r3.26（#2）：_order_state 会查真实交易所（okx swap get）确认撤单终态。默认桩成终态 "canceled"，
        # 既不触碰真实 OKX（本机 Pyodide 无子进程、VM 原生 pytest 会真连），又让 _drop_range_order 走正常结清路径；
        # r3.26.1：代码改成"状态未知(None)或仍 live 都不释放预留"，默认桩必须是终态，否则所有撤单测试都卡在
        # canceling 不结清；要验证"仍 live"/"状态未知"时各测试自行覆盖成 "live" / None。
        monkeypatch.setattr(c, "_order_state", lambda *a, **k: "canceled", raising=False)
    yield
