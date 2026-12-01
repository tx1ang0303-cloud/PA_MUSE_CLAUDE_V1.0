"""r3.2.2（用户 2026-11-30“熔断只算系统的”）：熔断只算系统自己开的已平仓位，用户手动开的仓不算；认不出的按系统算。"""
import importlib.util
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INST = "SOXL-USDT-SWAP"


@pytest.fixture
def tg(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("trade_guard_r322", ROOT / "trade_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "trade_state.json")
    monkeypatch.setattr(mod, "BASE", tmp_path)
    monkeypatch.setattr(mod, "BREAKER_OVERRIDE_FILE", tmp_path / "none.json")
    return mod


def _wire(monkeypatch, tg, rows, fills):
    def okx_json(*args, timeout=60):
        if args[:2] == ("account", "positions-history"):
            return rows
        if args[:2] == ("swap", "fills"):
            return fills
        return None
    monkeypatch.setattr(tg, "_okx_json", okx_json)


def test_breaker_counts_only_system_positions(monkeypatch, tg):
    now = time.time() * 1000
    t_sys, t_man, t_cli, t_unk = now - 3600e3, now - 3000e3, now - 2400e3, now - 1800e3
    rows = [{"instId": INST, "posSide": "long", "cTime": str(t_sys), "uTime": str(now - 60e3), "realizedPnl": "-20"},
            {"instId": INST, "posSide": "short", "cTime": str(t_man), "uTime": str(now - 50e3), "realizedPnl": "-80"},
            {"instId": INST, "posSide": "long", "cTime": str(t_cli), "uTime": str(now - 40e3), "realizedPnl": "-15"},
            {"instId": "TSLA-USDT-SWAP", "posSide": "long", "cTime": str(t_unk), "uTime": str(now - 30e3),
             "realizedPnl": "-5"}]
    fills = [{"posSide": "short", "side": "sell", "tag": "", "ts": str(t_man)},      # 用户在 App 里开的空单
             {"posSide": "long", "side": "buy", "tag": "CLI", "ts": str(t_cli)}]    # 系统下的单（带 CLI）
    _wire(monkeypatch, tg, rows, fills)
    tg.mark_owned(INST, "long", t_sys, "trigger")                                   # 系统认领过的仓
    tg.mark_owned(INST, "long", now - 10e3, "range")                                # 同方向又一笔：日志不覆盖
    pnl = tg.daily_realized_pnl([INST, "TSLA-USDT-SWAP"])
    assert pnl == -35.0 and tg._LAST_MANUAL_PNL[0] == -85.0                         # r3.4.2：认不出的 TSLA 按手动算
    logs = []
    assert tg.breaker_status([INST, "TSLA-USDT-SWAP"], logs.append) == "ok"        # 手动亏 80 不触发熔断
    assert "手动单 -85.00 不算" in logs[0]
    rows[0]["realizedPnl"] = "-80"
    assert tg.breaker_status([INST, "TSLA-USDT-SWAP"], logs.append) == "tripped"   # 系统自己亏到 95：熔断（r3.10 线 90）
    assert len(tg.load_state()["owned_log"]) == 2


def test_mixed_positions_do_not_count(monkeypatch, tg):
    now = time.time() * 1000
    rows = [{"instId": INST, "posSide": "long", "cTime": str(now - 100e3), "uTime": str(now - 10e3), "realizedPnl": "-70"}]
    _wire(monkeypatch, tg, rows, [])
    tg.mark_mixed(INST, "long", now - 100e3)
    assert tg.daily_realized_pnl([INST]) == 0.0 and tg._LAST_MANUAL_PNL[0] == -70.0


# ── r3.4.2：成交记录被挤出 100 条时，按系统的保护记录 / 下单计划认，都对不上按手动 ─────────────────────

def test_fills_window_exhausted_falls_back_to_protection_records_and_plans(monkeypatch, tg):
    now = time.time() * 1000
    t1, t2, t3 = now - 9000e3, now - 8000e3, now - 7000e3
    rows = [{"instId": INST, "posSide": "long", "cTime": str(t1), "uTime": str(now - 60e3), "realizedPnl": "-10",
             "openAvgPx": "38.0"},                                                  # 保护记录对得上：系统
            {"instId": INST, "posSide": "short", "cTime": str(t2), "uTime": str(now - 50e3), "realizedPnl": "-20",
             "openAvgPx": "39.0"},                                 # 计划对得上，但成交记录截断 → r3.24 起不信此回退、判手动
            {"instId": INST, "posSide": "long", "cTime": str(t3), "uTime": str(now - 40e3), "realizedPnl": "-90",
             "openAvgPx": "40.0"}]                                                  # 什么都对不上：手动
    _wire(monkeypatch, tg, rows, [{"posSide": "long", "side": "buy", "tag": "", "ts": str(now - 10e3)}] * 100)   # 100 条都是更新的手动成交：开仓成交被挤出去了
    tg.save_state({"positions": {f"{INST}|long": {"ctime": t1}},
                   "plans": {"p": {"instId": INST, "posSide": "short", "entry": 39.05}}})
    # P0-2（r3.24 审计）：成交记录到顶（100 条，截断）时，"价格邻近残留计划"的回退不可信 → 不再据此判系统（row2 短单），
    # 保守判手动，避免手动 50x SOXL 爆仓被当系统污染熔断/额度。保护记录（按 ctime 精确对上，row1 长单 -10）仍算系统。
    assert tg.daily_realized_pnl([INST]) == -10.0 and tg._LAST_MANUAL_PNL[0] == -110.0
