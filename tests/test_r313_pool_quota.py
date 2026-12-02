"""2026-11-30 r3.13：①候选池扩到每市场 24（原 r3.12，用户“更大候选池”稳妥档，门槛和每轮数不变）；
②动态总额度（用户“如果有盈利，是否盈利部分可以加到总额度里”，选“盈加亏减、封顶 1000”）：
total_margin() = clamp(基础 500 + 累计已实现系统单净盈亏, 地板 250, 封顶 1000)，赚了往上、亏了往下；
每单 4% 和每日上限按动态额度比例走；跨北京日把上一天的今日数归集进往日累计；查不到今天盈亏就沿用账本。
所有交易所调用在 conftest 里被打桩（trade_guard 整体替换成空壳，daily_realized_pnl 默认 0）。"""
from __future__ import annotations

import json

import auto_trade_cycle as cycle

DAY = 86_400
NOW1 = 1_800_000_000          # 固定 epoch（秒）；+8 时区约北京 2027-01-15 16:00
NOW2 = NOW1 + DAY             # 次日


def _refresh(monkeypatch, tmp_path, pnl, now=NOW1, ledger=None):
    """跑一次 refresh_quota：pnl = 今天系统单净盈亏（None 表示查不到）；ledger = 预置的账本内容。"""
    qf = tmp_path / "quota.json"
    if ledger is not None:
        qf.write_text(json.dumps(ledger), encoding="utf-8")
    monkeypatch.setattr(cycle, "QUOTA_FILE", qf)
    monkeypatch.setattr(cycle, "log", lambda m: None)
    monkeypatch.setattr(cycle, "_system_pnl_today", lambda inst_ids, now=None: pnl)
    out = cycle.refresh_quota(["X-USDT-SWAP"], now=now)
    return out, (json.loads(qf.read_text(encoding="utf-8")) if qf.exists() else None)


# ── 候选池扩大 ──────────────────────────────────────────────────────────────────

def test_pool_cap_and_params_are_8():
    assert cycle.POOL_MAX_PER_MARKET == 8  # r4.0：24 → 8，固定 8+8 核心池
    assert cycle.UNIVERSE_PARAMS["stocks"]["max_pool"] == 8
    assert cycle.UNIVERSE_PARAMS["crypto"]["max_pool"] == 8
    # 门槛不变
    assert cycle.UNIVERSE_PARAMS["stocks"]["min_turnover"] == 1_000_000.0
    assert cycle.UNIVERSE_PARAMS["crypto"]["min_turnover"] == 20_000_000.0


def test_new_candidates_present_and_lists_clean():
    assert {"CRM", "QCOM", "MRVL", "PDD"} <= set(cycle.EXTRA_STOCKS)
    assert {"POL", "PEPE", "MKR", "RENDER"} <= set(cycle.EXTRA_CRYPTO)
    # 不重复、股票/币不交叉、不和核心池重名
    assert len(set(cycle.EXTRA_STOCKS)) == len(cycle.EXTRA_STOCKS)
    assert len(set(cycle.EXTRA_CRYPTO)) == len(cycle.EXTRA_CRYPTO)
    assert not set(cycle.EXTRA_STOCKS) & set(cycle.EXTRA_CRYPTO)
    core = {s["symbol"] for s in cycle._CORE_STOCKS} | {s["symbol"] for s in cycle._CORE_CRYPTO}
    assert not (set(cycle.EXTRA_STOCKS) | set(cycle.EXTRA_CRYPTO)) & core
    # 新加的半导体归到同一相关组（同组每轮只做一个）
    for s in ("QCOM", "TXN", "MRVL"):
        assert cycle.CORRELATION_GROUPS[s] == "semis_nasdaq"


# ── 动态总额度 ──────────────────────────────────────────────────────────────────

def test_profit_raises_quota_and_scales_limits(monkeypatch, tmp_path):
    out, led = _refresh(monkeypatch, tmp_path, pnl=200.0)
    assert out == cycle.total_margin() == 700.0            # 500 + 200
    assert cycle.day_risk_limit() == 110.0                 # r3.16：90 + (700-500)×0.10（超基础部分按 0.10）
    assert abs(cycle.risk_usdt_for(cycle.RISK_REF_FACTOR) - 700.0 * 0.04) < 1e-9   # 确认单能亏的随额度放大
    assert led == {"bjdate": cycle._bj_date_str(NOW1), "today_pnl": 200.0, "banked_pnl": 0.0}


def test_loss_lowers_quota_but_not_below_floor(monkeypatch, tmp_path):
    _refresh(monkeypatch, tmp_path, pnl=-120.0)
    assert cycle.total_margin() == 380.0                   # 500 - 120
    _refresh(monkeypatch, tmp_path, pnl=-300.0)
    assert cycle.total_margin() == 250.0                   # 500-300=200 → 卡在地板 250
    assert cycle.day_risk_limit() == 45.0                  # 250 × 0.18


def test_profit_is_capped_at_1000(monkeypatch, tmp_path):
    _refresh(monkeypatch, tmp_path, pnl=800.0)
    assert cycle.total_margin() == 1000.0                  # 500+800=1300 → 封顶 1000
    assert cycle.day_risk_limit() == 140.0                 # r3.16：90 + (1000-500)×0.10 = 140（14%，不再是 180/18%）


def test_banks_previous_day_into_cumulative(monkeypatch, tmp_path):
    # 第一天赚 100 → 额度 600，账本记下今日 100
    _, led1 = _refresh(monkeypatch, tmp_path, pnl=100.0, now=NOW1)
    assert cycle.total_margin() == 600.0 and led1["today_pnl"] == 100.0 and led1["banked_pnl"] == 0.0
    # 次日赚 50 → 把昨天的 100 归集进往日累计，今天 50，合计 150 → 额度 650
    out2, led2 = _refresh(monkeypatch, tmp_path, pnl=50.0, now=NOW2,
                          ledger={"bjdate": cycle._bj_date_str(NOW1), "today_pnl": 100.0, "banked_pnl": 0.0})
    assert out2 == 650.0
    assert led2 == {"bjdate": cycle._bj_date_str(NOW2), "today_pnl": 50.0, "banked_pnl": 100.0}


def test_failsafe_uses_ledger_when_today_pnl_unavailable(monkeypatch, tmp_path):
    # 今天查不到盈亏（pnl=None）：沿用账本里的今日 80 + 往日 120，额度稳在 700，不塌回基础
    _refresh(monkeypatch, tmp_path, pnl=None, now=NOW1,
             ledger={"bjdate": cycle._bj_date_str(NOW1), "today_pnl": 80.0, "banked_pnl": 120.0})
    assert cycle.total_margin() == 700.0


def test_syncs_breaker_daily_loss_limit(monkeypatch, tmp_path):
    _refresh(monkeypatch, tmp_path, pnl=200.0)
    assert cycle.trade_guard.DAILY_LOSS_LIMIT == cycle.day_risk_limit() == 110.0   # r3.16：90 + (700-500)×0.10


def test_system_pnl_today_reads_guard(monkeypatch, tmp_path):
    # 不打桩 _system_pnl_today，走真实路径：读 trade_guard.daily_realized_pnl（conftest 的空壳）
    qf = tmp_path / "quota.json"
    monkeypatch.setattr(cycle, "QUOTA_FILE", qf)
    monkeypatch.setattr(cycle, "log", lambda m: None)
    monkeypatch.setattr(cycle.trade_guard, "daily_realized_pnl", lambda inst_ids: 150.0)
    monkeypatch.setattr(cycle.trade_guard, "_LAST_SYSTEM_PNL", [None, 0.0], raising=False)
    cycle.refresh_quota(["X-USDT-SWAP"], now=NOW1)
    assert cycle.total_margin() == 650.0                   # 500 + 150


def test_unavailable_and_no_ledger_stays_at_base(monkeypatch, tmp_path):
    out, _ = _refresh(monkeypatch, tmp_path, pnl=None)     # 没账本、又查不到：就是基础 500
    assert out == 500.0 and cycle.day_risk_limit() == 90.0


# ── 审查修正 Bug A：跨北京日午夜，熔断缓存里是昨天的累计，不能当成今天 ─────────────────────────

MIDNIGHT = 1_800_115_200          # 一个北京日 00:00（固定 +8；(MIDNIGHT+28800) 是 86400 的整数倍）


def test_cross_day_cache_is_rejected(monkeypatch):
    now = float(MIDNIGHT + 60)                             # 今天 00:01
    monkeypatch.setattr(cycle.time, "time", lambda: now)
    monkeypatch.setattr(cycle.trade_guard, "daily_realized_pnl", lambda inst_ids: 3.0)   # 今天现查 ≈ 3
    monkeypatch.setattr(cycle.trade_guard, "_LAST_SYSTEM_PNL",
                        [100.0, float(MIDNIGHT - 120)], raising=False)   # 120 秒前（昨天 23:58）记的昨天累计 +100
    assert cycle._system_pnl_today(["X"], now=now) == 3.0              # 缓存虽新但隔了北京日 → 现查
    monkeypatch.setattr(cycle.trade_guard, "_LAST_SYSTEM_PNL", [100.0, now - 30], raising=False)  # 00:00:30，仍今天
    assert cycle._system_pnl_today(["X"], now=now) == 100.0           # 同一天 → 用缓存


def test_refresh_does_not_double_count_at_midnight(monkeypatch, tmp_path):
    now = float(MIDNIGHT + 60)
    qf = tmp_path / "q.json"
    monkeypatch.setattr(cycle.time, "time", lambda: now)
    monkeypatch.setattr(cycle, "QUOTA_FILE", qf)
    monkeypatch.setattr(cycle, "log", lambda m: None)
    qf.write_text(json.dumps({"bjdate": cycle._bj_date_str(MIDNIGHT - 3600),   # 账本停在昨天 +100
                              "today_pnl": 100.0, "banked_pnl": 0.0}), encoding="utf-8")
    monkeypatch.setattr(cycle.trade_guard, "_LAST_SYSTEM_PNL", [100.0, float(MIDNIGHT - 120)], raising=False)
    monkeypatch.setattr(cycle.trade_guard, "daily_realized_pnl", lambda inst_ids: 0.0)   # 今天现查 ≈ 0
    cycle.refresh_quota(["X-USDT-SWAP"], now=now)
    assert cycle.total_margin() == 600.0   # 昨天 100 归集 + 今天 0 = 100（修前会把缓存的 100 再算一次 → 700）
