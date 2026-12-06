#!/usr/bin/env python3
"""手动仓保护的快速检查。调度器应每分钟调用。SOXL 持仓每轮检查，
其余标的由 due 决定频率。持仓和挂单的核对交给 trade_guard。
和周期共用 auto_trade.lock，周期持锁时跳过本轮。

用法（VM，仓库根目录）：.venv-pa/bin/python ops/manual_guard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))


def held_pool_insts(rows, pool_insts) -> list:
    """账户持仓里属于标的池、张数大于 0 的 instId（去重、保持顺序）。"""
    out = []
    for r in rows or []:
        try:
            inst, pos = r.get("instId"), float(r.get("pos") or 0)
        except (AttributeError, TypeError, ValueError):
            continue
        if inst in pool_insts and pos > 0 and inst not in out:
            out.append(inst)
    return out


def _near_bell(now_utc, cycle, minutes: int = 15) -> bool:
    """正股盘前开始（04:00）、开盘（09:30）、收盘（16:00，提前收盘日 13:00）、盘后结束（20:00）前后 minutes 分钟内。"""
    try:
        from zoneinfo import ZoneInfo
        et = now_utc.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        return True
    if not cycle._us_trading_day(et.date()):
        return False
    close = (13, 0) if et.date().isoformat() in cycle.US_EARLY_CLOSES else (16, 0)
    for h, m in ((4, 0), (9, 30), close, (20, 0)):
        bell = et.replace(hour=h, minute=m, second=0, microsecond=0)
        if abs((et - bell).total_seconds()) <= minutes * 60:
            return True
    return False


def due(inst: str, now_utc, cycle) -> bool:
    """这一分钟要不要查这个标的（r3.4，用户 2026-11-30“监控时间要动态调整……周末单、隔夜单、币单、股票单”
    “还要考虑竞价和开盘那一瞬间的波动”）：股票在隔夜、周末、盘前盘后、开盘收盘前后 15 分钟每分钟查；SOXL 持仓始终每分钟检查，其余股票在正股常规
    时段交给 5 分钟一轮的周期；币每 2 分钟查。"""
    if inst == "SOXL-USDT-SWAP":
        return True
    if not any(x["inst"] == inst for x in cycle.POOL_STOCKS):
        return now_utc.minute % 2 == 0
    if cycle.in_us_session(now_utc) and not _near_bell(now_utc, cycle):
        return False
    return True


def main() -> int:
    try:
        import fcntl
        lock = open(BASE / "auto_trade.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        return 0   # 周期正在跑（或拿不到锁）：这一分钟跳过
    import auto_trade_cycle as cycle
    import trade_guard
    rows = trade_guard._ok_rows(trade_guard._okx_json("account", "positions"))
    if rows is None:
        cycle.log("ALERT 手动仓快检未能读取持仓，覆盖未知。")
        return 1
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    specs = {s["inst"]: s for s in cycle.POOL}
    for inst in [i for i in held_pool_insts(rows, set(specs)) if due(i, now, cycle)]:
        try:
            spec = specs[inst]
            trade_guard.protect_manual_positions(inst, cycle.log, spec["tick_sz"], spec.get("ct_val", 1.0))
        except Exception as e:
            cycle.log(f"[{inst}] 手动仓快速检查异常：{e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
