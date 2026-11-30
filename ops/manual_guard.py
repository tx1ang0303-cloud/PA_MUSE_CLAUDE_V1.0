#!/usr/bin/env python3
"""手动仓兜底止损的快速检查（r3.3）。

用户 2026-11-30：“我自己操作会存在保护来不及挂的情况”“多空双爆”“我就是突然就爆仓了”，选“只防爆仓”。
5 分钟一轮的周期太慢，这个脚本每分钟跑一次（Muse 的调度器），只做一件事：池内标的上用户自己开的、完全没有止损的仓，
挂一张只防爆仓的兜底止损（trade_guard.protect_manual_positions；用户自己的单一张不碰，用户挂了止损就撤掉系统这张）。
和周期共用 auto_trade.lock：周期在跑时这一分钟直接跳过，两边不会同时写 trade_state.json。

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
        return 0   # 查不到持仓：下一分钟再看
    ticks = {s["inst"]: s["tick_sz"] for s in cycle.POOL}
    for inst in held_pool_insts(rows, set(ticks)):
        try:
            trade_guard.protect_manual_positions(inst, cycle.log, ticks[inst])
        except Exception as e:
            cycle.log(f"[{inst}] 手动仓快速检查异常：{e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
