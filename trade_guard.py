#!/usr/bin/env python3
"""每轮防护检查（防裸奔 + 熔断），供 auto_trade_cycle.py 调用。

1. 清过期挂单：未成交的限价单，超过 120 分钟没成交，或价格偏离现价 >2%，就撤掉，
   防止下一轮新信号来了、旧单按过时价格成交。止盈限价挂单（平仓方向）不算，不撤（r2.4）。
2. 裸仓补保护单：持仓缺止损条件单或缺止盈（r2.4 起止盈是限价挂单，也认条件单）时，按 state 里记的
   SL/TP1/TP2 只补缺的腿（止盈先挂限价，挂不上退回条件单）；state 里没有就用下单时记的计划（按入场价取用）；
   再没有就用 Tier 2b 计划文件；最后用现价 ±1% 止损 / ±2% TP1 / ±3% TP2
   （多/空反向）兜底，宁可紧一点也不裸奔。2026-11-29：不再用“最新决策”
   文件取价位——它每 15 分钟变一次，不能用来保护已有仓位。
3. 每日熔断：当天已实现盈亏 <= -10 USDT 时，当天不再开新仓（防护检查照常跑）。

只读不写 Key；所有操作都记日志。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

# r3.2.3：测试时用 PA_GUARD_BASE 指到临时目录，绝不读 VM 上的真实状态文件（熔断取消开关、区间状态）；线上不设这个变量
BASE = Path(os.environ.get("PA_GUARD_BASE") or "/home/hatch/workspace/okx-demo-setup")
STATE_FILE = BASE / "trade_state.json"
DAILY_LOSS_LIMIT = 90.0  # r3.10 A 档（用户 2026-11-30“那就按A来先，师傅可以稍微再放大一些？4%？”）：60 → 90；此前 USDT，用户 2026-11-29 01:01 定单笔加大到 100/50，熔断 -40→-60（原 2026-11-28 05:03 从 10 按比例放到 40，额度 50→200）
STALE_MINUTES = 120  # 用户 2026-11-28 11:49 全放宽：从 60 放到 120，远单多一倍时间等回踩
MAX_DEV = 0.02  # 用户 2026-11-28 11:49 全放宽：偏离上限 1% -> 2%（桥接规则 6 同步改）
TIME_STOP_HOURS = 8  # 平仓设计（用户 2026-11-28 11:23 三项全做）：持仓超 8 小时未碰 TP1，市价平掉


def _okx_profile() -> str:
    return os.environ.get("PA_OKX_PROFILE", "").strip() or "live"


def _okx_json(*args, timeout=60):
    try:
        r = subprocess.run(["okx", "--profile", _okx_profile(), "--json", *args],
                           capture_output=True, text=True, timeout=timeout)
        return json.loads(r.stdout)
    except Exception:
        return None


def _okx(*args, timeout=60):
    r = subprocess.run(["okx", "--profile", _okx_profile(), *args],
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode == 0, r.stdout + r.stderr


def _rows(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("data") or []
    return []


def _ok_rows(data):
    """只有拿到真正的行列表才返回它，否则返回 None（调用方按未知处理）。
    OKX --json 成功时返回裸数组；失败时 stdout 为空（_okx_json 返回 None）。
    绝不能把查询失败当成空列表，否则护栏会被一次偶发失败绕过——
    这正是 2026-11-28 12:02 open_orders、12:13 positions 两次事故的根因，
    复查发现 active_algos / open_positions / 平仓记录查询还有同样的洞。"""
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and data.get("code") in (None, "0"):
        rows = data.get("data")
        if isinstance(rows, list):
            return rows
    return None


def _f(v):
    try:
        if v is None or str(v).strip() == "":
            return None
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def live_price(inst_id: str):
    data = _okx_json("market", "ticker", inst_id)
    for row in _rows(data):
        v = _f(row.get("last"))
        if v:
            return v
    return None


def open_orders(inst_id: str):
    """返回未成交挂单。查询失败返回 None（调用方必须按未知处理，绝不可当成无挂单，
    否则防重复下单的护栏会被一次偶发查询失败绕过——2026-11-28 12:02 轮就是这么
    漏掉已挂的 SOXL Tier 2a 单、又下一张相同 Tier 2b 单的）。
    只有裸数组才算成功；失败时 stdout 为空，绝不可当成空列表。"""
    for _ in range(2):
        rows = _ok_rows(_okx_json("swap", "orders", "--instId", inst_id))
        if rows is not None:
            # r3.0：部分成交的挂单也还挂着（剩下的会继续成交），同样要管——原来只认 live，部分成交的单
            # 既挡不住重复下单、也不会被清过期，区间单部分成交后还会失管、收尾时撤不到
            return [r for r in rows
                    if (r.get("state") or "live") in ("live", "partially_filled")]
        time.sleep(2)
    return None


def active_algos(inst_id: str):
    """返回生效中的算法单。查询失败返回 None（调用方必须按未知处理：
    attach 绝不能把查不到保护单当成没有保护单，否则会重复挂单；
    reconcile 也不能在查不到持仓时乱撤单）。"""
    rows = _ok_rows(_okx_json("swap", "algo", "orders", "--instId", inst_id))
    if rows is None:
        return None
    # r2.9：条件触发单是还没成交的入场单，不是保护单。默认查询本来看不到它（2026-11-30 实测），这里再排除一次：
    # 万一 CLI 以后把它列进来，对账会把它当成“没有对应持仓的孤儿单”撤掉。
    return [r for r in rows
            if (r.get("state") or "effective") in ("effective", "live")
            and (r.get("ordType") or "") != "trigger"]


def open_positions(inst_id: str):
    """返回持仓列表。查询失败返回 None（调用方必须按未知处理，绝不可当成无仓位：
    reconcile 会把查不到持仓时所有保护单都当成孤儿撤掉；close_position_market
    的平仓核对也会把查不到当成已平掉而谎报成功）。"""
    rows = _ok_rows(_okx_json("account", "positions", "--instId", inst_id))
    if rows is None:
        return None
    out = []
    for e in rows:
        if inst_id == _SOXL:
            # In hedge mode invalid quantities are unknown. Never report flat.
            if not isinstance(e, dict) or e.get("instId", inst_id) != inst_id:
                return None
            size = _f(e.get("pos"))
            if size is None or not math.isfinite(size) or size < 0:
                return None
        pos = _f(e.get("pos")) or 0
        if pos > 0:
            out.append({"posSide": e.get("posSide"), "pos": pos,
                        "avgPx": _f(e.get("avgPx")),
                        "margin": _f(e.get("margin")) or 0,
                        "cTime": _f(e.get("cTime")),
                        "liqPx": _f(e.get("liqPx")),                       # r3.3 手动仓兜底止损用
                        "lever": _f(e.get("lever")),                       # r3.11 手动仓浮盈保护门槛按杠杆
                        "mgnMode": e.get("mgnMode") or "isolated"})
    return out


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8")) \
            if STATE_FILE.exists() else {}
    except Exception:
        return {}


def save_state(state: dict):
    # 原子写（r3.15）：先写临时文件再 os.replace，进程在写一半时被杀不会留下半个 JSON 让 load_state 读成 {}、
    # 把 positions / manual_guard 记录清空导致保护单与兜底止损失管。pid 后缀避免和 manual_guard 并发写撞车。
    tmp = STATE_FILE.with_name(STATE_FILE.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def cancel_stale_orders(inst_id: str, log, keep_ids=None) -> list[str]:
    """撤掉过期/偏离的未成交限价单，返回撤掉的 ordId。
    keep_ids（r3.0）：区间系统自己管的挂单（按区间重挂、收尾时撤），这里不按年龄和偏离撤。"""
    keep = {str(x) for x in (keep_ids or ())}
    px_now = live_price(inst_id)
    if px_now is None:
        # 2026-11-28 复查 L3：拿不到现价时本轮只按挂单年龄撤单，不判偏离（dev 会是 0，
        # 不会误撤，但要记一条日志，免得偏离规则静默失效）。
        log(f"[{inst_id}] 拿不到现价，本轮只按挂单年龄撤单，不判偏离。")
    cancelled = []
    orders = open_orders(inst_id)
    if orders is None:
        log(f"[{inst_id}] 查挂单失败，跳过本轮清挂单检查。")
        return []
    from pa_agent_bridge_live_soxl import is_close_order
    for o in orders:
        if (o.get("ordType") or "") not in ("limit", "post_only"):
            continue
        if is_close_order(o):
            continue  # 止盈限价挂单（平仓方向，r2.4）不是过期入场单，不撤；它跟着持仓，由对账清理
        ord_id = o.get("ordId") or o.get("ord_id")
        if not ord_id:
            continue
        if (str(ord_id) in keep or f"client:{o.get('clOrdId')}" in keep
                or "__range_snapshot_unavailable__" in keep):
            continue  # r3.0：区间系统的挂单由它自己管
        if not is_system_order(o):
            continue  # r3.0：用户手动挂的单不撤（用户定“防护只管系统单”）
        px = _f(o.get("px"))
        c_time = _f(o.get("cTime"))
        age_min = (time.time() * 1000 - c_time) / 60000 if c_time else 9999
        dev = abs(px - px_now) / px_now if (px and px_now) else 0
        reason = None
        if age_min > STALE_MINUTES:
            reason = f"已挂 {age_min:.0f} 分钟未成交"
        elif dev > MAX_DEV:
            reason = f"价格偏离现价 {dev:.1%}"
        if reason:
            ok, out = _okx("swap", "cancel", inst_id, "--ordId", str(ord_id))
            if ok:
                cancelled.append(str(ord_id))
                log(f"[{inst_id}] 撤过期挂单 {ord_id}（{reason}，挂单价 {px}，现价 {px_now}）")
            else:
                log(f"[{inst_id}] 撤单失败 {ord_id}：{out[-300:]}")
    return cancelled


def attach_missing_oco(inst_id: str, lot_sz: float, log,
                       decision_path: Path | None = None,
                       tick_sz: float = 0.01) -> list[str]:
    """给没有保护单的持仓补挂 OCO。返回补挂的方向列表。
    按腿补：只补缺的腿（止损腿 / 止盈腿分开算），因为 place_protection 可能
    只挂上部分腿就失败，剩下的腿不能被“有单就算有保护”漏掉。
    查询失败（None）时整轮跳过，绝不把查不到当成没有保护单而重复挂单。
    2026-11-29：decision_path 参数保留（调用方仍传），但不再用它取价位——
    最新决策不能用来保护已有仓位，见函数内注释。"""
    import sys
    sys.path.insert(0, str(BASE))
    from pa_agent_bridge_live_soxl import (run_cmd, split_tps, round_tick, place_tp_legs,
                                           tp_limit_orders, build_sl_algo_cmd, sl_legs)
    algos = active_algos(inst_id)
    if algos is None:
        log(f"[{inst_id}] 查算法单失败，跳过本轮裸仓检查。")
        return []
    # r2.4：止盈可能是限价挂单（不在算法单里），要一起查；查不到就整轮跳过，绝不重复挂
    orders_all = _ok_rows(_okx_json("swap", "orders", "--instId", inst_id))
    if orders_all is None:
        log(f"[{inst_id}] 查挂单失败，跳过本轮裸仓检查。")
        return []
    positions = open_positions(inst_id)
    if positions is None:
        log(f"[{inst_id}] 查持仓失败，跳过本轮裸仓检查。")
        return []
    state = load_state()
    saved = state.get("positions") or {}
    # 候选保护价位（按优先级）：state 记录 > 下单时记的计划 > Tier 2b 计划文件。
    # 2026-11-29 修复：删掉“最新决策”这一档——最新决策每 15 分钟变一次，
    # 限价单在两轮之间成交时，防护会用后来那个决策的价位，跟下单的计划完全
    # 是两回事。ETH 空单就是这么被推远的：计划 TP1 1645.9，实际挂成 1638.5，
    # 浮盈 +1.21 没触发，反向打止损 -1.46。
    # 每个候选都要核对入场价贴着当前持仓均价（2% 内）：state 按标的+方向存，
    # 不按仓位存，上一笔单的记录会套到新仓位上——2026-11-28 复查发现的同类缺陷。
    # 2026-11-29 修复：state 增加 plans 字典，按订单（标的|方向|入场价）记，
    # 桥接下单时就记计划，防护按入场价取用，不再按标的+方向取旧记录。
    def _cand_ok(cand, avg_px):
        entry = (cand or {}).get("entry")
        if not entry or not avg_px:
            return False
        return abs(entry - avg_px) / avg_px <= 0.02
    # 下单时记的计划（桥接下单即记，按订单存）：先收齐本标的的计划，
    # 循环里再按入场价取用，只认贴着均价 0.5% 内的，避免旧计划套到新仓上。
    plan_list = []
    try:
        plans = state.get("plans") or {}
        for _pk, _pv in plans.items():
            if not isinstance(_pv, dict):
                continue
            if _pv.get("instId") != inst_id:
                continue
            if _pv.get("posSide") and _f(_pv.get("sl")) and _f(_pv.get("tp1")) \
                    and _f(_pv.get("entry")):
                plan_list.append(_pv)
    except Exception:
        plan_list = []
    # Tier 2b 合成计划文件里的同向 SL/TP（备用）：最新决策文件通常是 wait/reject，
    # 不带计划；而 Tier 2b 填单的计划只写在 decision_tier2b.json 里，裸仓很可能就是它。
    t2b_prot = {}
    try:
        sym = inst_id.split("-")[0].lower()
        t2b_path = BASE / f"headless_out_{sym}_live" / "decision_tier2b.json"
        if t2b_path.exists():
            d = json.loads(t2b_path.read_text(encoding="utf-8"))
            dec = d.get("stage2_decision") or {}
            side = "long" if dec.get("order_direction") in ("做多", "long") \
                else "short" if dec.get("order_direction") in ("做空", "short") else None
            if side and _f(dec.get("stop_loss_price")) and _f(dec.get("take_profit_price")):
                t2b_prot[side] = {"sl": _f(dec.get("stop_loss_price")),
                                  "tp1": _f(dec.get("take_profit_price")),
                                  "tp2": _f(dec.get("take_profit_price_2")),
                                  "entry": _f(dec.get("entry_price"))}
    except Exception:
        pass
    fixed = []
    recorded = []   # r3.2：只补了记录 / 已平掉的方向（也要存 state）
    for p in positions:
        side = p["posSide"]
        if position_owner(inst_id, p) != "system":
            log(f"[{inst_id}] {side} 仓不是系统开的（手动单，或这一轮认不出），防护不管。")
            continue
        side_algos = [a for a in algos if a.get("posSide") == side]
        has_sl = any(_f(a.get("slTriggerPx")) for a in side_algos)
        has_tp = any(_f(a.get("tpTriggerPx")) for a in side_algos) \
            or bool(tp_limit_orders(orders_all, side))
        key = f"{inst_id}|{side}"
        avg = p["avgPx"] or live_price(inst_id)
        rec0 = _rec_for(saved.get(key), p)   # r3.2 审查修正：按开仓时间认，旧仓的记录不套到新仓上
        sl = tp1 = tp2 = tp3 = None
        stages = []
        src = None
        # 候选优先级：state 记录 > 下单时记的计划（按入场价 0.5% 紧匹配）> Tier 2b 计划。
        # 2026-11-29：删掉“最新决策”——它每 15 分钟变一次，不能用来保护已有仓位。
        plan_cand = None
        if avg:
            _matches = [pv for pv in plan_list
                        if pv.get("posSide") == side
                        and (not pv.get("market_order_id") or _f(pv.get("cTime")) == _f(p.get("cTime")))
                        and abs(_f(pv.get("entry")) - avg) / avg <= 0.005]
            if _matches:
                # 同一标的+方向可能有多条计划（先后下单），取最近一条
                _pv = _matches[-1]
                plan_cand = {"sl": _f(_pv.get("sl")), "tp1": _f(_pv.get("tp1")),
                             "tp2": _f(_pv.get("tp2")), "entry": _f(_pv.get("entry")),
                             "tp3": _f(_pv.get("tp3")), "stages": list(_pv.get("stages") or [])}   # r3.2
                if _pv.get("market_order_id") and _pv.get("runner") and _pv.get("runner_atr"):
                    plan_cand.update(runner=True, runner_atr=_pv["runner_atr"])
        # r3.2 审查修正：系统仓的止损止盈都在、却没有这笔仓的记录（桥接复查查询失败时不写），按下单计划补上记录，
        # 否则永远不保本、TP1 之后还会被时间止损平掉
        if has_sl and has_tp and not rec0:
            if plan_cand and _cand_ok(plan_cand, avg):
                saved[key] = _new_rec(inst_id, side, p, plan_cand, stages_placed=True,
                                      **{k: plan_cand[k] for k in ("runner", "runner_atr") if k in plan_cand})
                recorded.append(side)
                log(f"[{inst_id}] {side} 仓保护单都在、没有记录：按下单计划补上记录。")
            continue
        # r3.2 分段止损：触发单 / 区间单成交时交易所只挂了附带的结构止损，前两段要补上（补一次；保本后不再分段）
        stage_due = has_sl and bool(rec0.get("stages")) and not rec0.get("stages_placed") \
            and not rec0.get("breakeven")
        if has_sl and has_tp and not stage_due:
            continue
        if has_sl and has_tp and not _stages_fit(inst_id, side, p, rec0.get("stages"), side_algos, lot_sz):
            continue   # 持仓太小分不出更多段：等仓位长大（区间单可能还在成交）再补，这一轮不动
        for name, cand in (("state 记录", rec0 or None),
                           ("下单计划", plan_cand),
                           ("Tier 2b 计划", t2b_prot.get(side))):
            if cand and _cand_ok(cand, avg):
                sl, tp1, tp2 = cand["sl"], cand["tp1"], cand.get("tp2")
                tp3, stages = cand.get("tp3"), list(cand.get("stages") or [])
                src = name
                break
        if src is None:
            # 兜底：按均价算（多：SL -1%，TP1 +1.5%，TP2 +2%；空反向）
            # 2026-11-29 用户定改：原来 TP1 +2% / TP2 +3% 太宽，15 分钟里够不着，
            # 浮盈不触发、反向打止损（ETH 空单就是这么亏的）。收紧到 1.5%/2%。
            # 2026-11-28 14:20 优化：原来 SL -2.5% / TP1 +4% / TP2 +6% 太宽，
            # 10x 仓位 2.5% 就是 25% 保证金——XRP 多单 12:29 成交后就这么一路
            # 流血到 -0.89，计划止损 0.9483 早被破了，兜底还在 0.93 远远挂着。
            # 价格按 tick 取整：round(..., 2) 在 DOGE（~0.15）上会把止损
            # 四舍五入回入场价，等于没有止损——2026-11-28 复查发现。
            if not avg:
                log(f"[{inst_id}] {side} 仓无保护单且拿不到价格，跳过补挂。")
                continue
            if side == "long":
                sl = round_tick(avg * 0.99, tick_sz)
                tp1 = round_tick(avg * 1.015, tick_sz)
                tp2 = round_tick(avg * 1.02, tick_sz)
            else:
                sl = round_tick(avg * 1.01, tick_sz)
                tp1 = round_tick(avg * 0.985, tick_sz)
                tp2 = round_tick(avg * 0.98, tick_sz)
            src = "兜底价"
        # 价位一律按 tick 取整（2026-11-28 复查）：决策/state 里的价位未经取整，
        # 浮点误差（如 9.181000000000001）会让 OKX 直接拒单，而 run_cmd 只看进程
        # 退出码，拒单也被当成成功——LINK 空单因此一直没有止损。兜底价已取整，再取一次无影响。
        sl = round_tick(sl, tick_sz)
        tp1 = round_tick(tp1, tick_sz)
        tp2 = round_tick(tp2, tick_sz) if tp2 else None
        tp3 = round_tick(tp3, tick_sz) if tp3 else None
        long = side == "long"
        # r3.2：前两段止损只认严格在入场价和止损之间的（离入场价近的在前）；保本 / 锁利后止损只有一段（记录里的 sl）
        stages = [] if rec0.get("breakeven") else sorted(
            {round_tick(_f(s), tick_sz) for s in stages if _f(s) and avg
             and ((sl < _f(s) < avg) if long else (avg < _f(s) < sl))}, reverse=long)[:2]
        tp_done = int(rec0.get("tp_done") or 0)
        tps_left = [x for x in (tp1, tp2, tp3) if x][tp_done:]   # 已经成交过的止盈段不再挂
        need_stages = bool(stages) and not rec0.get("stages_placed")
        missing = ("止损" if not has_sl else "") + ("止盈" if not has_tp else "") \
            + ("分段止损" if has_sl and need_stages else "")
        log(f"[{inst_id}] {side} 仓 {p['pos']} 张缺{missing}腿，按{src}补挂 "
            f"SL {stages + [sl]} / TP {tps_left}")
        # 先补止损（条件单市价，r3.2 分段、碰价就平），再补止盈（r2.4：限价挂单，挂不上的腿退回条件单；
        # place_tp_legs 自己复查）。止损失败也照样去补止盈：两条腿互不依赖，不能因为一条失败就让另一条也空着。
        live = live_price(inst_id) if (stages or not has_sl) else None
        if not has_sl and live and ((sl >= live) if long else (sl <= live)):
            # r3.2 审查修正：止损价已经被越过（交易所会拒单，每轮都挂不上、仓位一直裸着；保本 / 锁利后也不做时间止损）：
            # 止损的意思就是平掉，市价平
            log(f"[{inst_id}] {side} 仓没有止损，止损价 {sl} 已被越过（现价 {live}）：按止损市价平掉。")
            if close_position_market(inst_id, side, log):
                saved.pop(key, None)
                recorded.append(side)
            continue
        stages_ok = True
        if not has_sl:
            use = [s for s in stages if live is None or ((s < live) if long else (s > live))]   # 已越过的段不挂
            legs = sl_legs(sl, use, p["pos"], lot_sz)
            oks = [run_cmd(build_sl_algo_cmd(inst_id, side, px, s)) for px, s in legs]
            ok_sl_cmd = any(oks)
            if ok_sl_cmd and not all(oks):   # 有段没挂上：这几段的张数挂到结构止损上，下一轮对账再分
                miss = round(sum(s for (_, s), ok in zip(legs, oks) if not ok), 8)
                run_cmd(build_sl_algo_cmd(inst_id, side, sl, miss))
            if len(legs) > 1:
                log(f"[{inst_id}] {side} 仓止损分 {len(legs)} 段（碰价就平）：{legs}")
        else:
            ok_sl_cmd = True
            if need_stages:
                stages_ok = _add_sl_stages(inst_id, side, p, stages, lot_sz, log, live)
        ok_tp_place, tp_how = (True, "")
        # A proven poll fill has a recorded order plan before its first protection record.
        if plan_cand and plan_cand.get("runner") and not rec0.get("runner"):
            rec0 = dict(rec0, runner=True, runner_atr=plan_cand["runner_atr"])
        if not has_tp and tps_left:
            # r3.26.1（#4）：runner 单只把「持仓 − 固定尾仓」分给止盈，尾仓留给 protect_profits 的 ATR 跟踪；
            # 尾仓按原始开仓张数固定（非 runner tail=0、与原来一样）。止损（上面）仍覆盖全仓，尾仓不裸奔。
            from pa_agent_bridge_live_soxl import runner_tail_lots as _tail_lots
            # 只对 r3.18 的 ATR 跟踪 runner（runner_atr 且无 tp3）留尾仓；r3.6 区间转趋势 runner（有 runner_edge/tp3）不留
            _atr_runner = bool(rec0.get("runner") and rec0.get("runner_atr") and not tp3)
            _tail = _tail_lots(max(_f(rec0.get("sz")) or 0, p["pos"]), lot_sz, _atr_runner)
            _tp_cover = max(0.0, round(p["pos"] - _tail, 8))
            if _tp_cover > 0:
                ok_tp_place, tp_how = place_tp_legs(inst_id, side, split_tps(_tp_cover, tps_left, lot_sz),
                                                    tick_sz)
                log(f"[{inst_id}] {side} 仓止盈补挂：{tp_how}" + (f"（留尾仓 {_tail}）" if _tail else ""))
            else:
                tp_how = "末段尾仓，交给 ATR 跟踪"   # runner 已到末段：不挂固定止盈
        ok = ok_sl_cmd and ok_tp_place
        if ok and not has_sl:
            # 复查：run_cmd 只看进程退出码，OKX 拒单时 CLI 仍可能返回 0，
            # 必须复查算法单确实存在，否则 state 会误记为已保护。
            after = active_algos(inst_id)
            if after is None:
                log(f"[{inst_id}] 补挂后查算法单失败，无法确认止损是否挂上，本轮不记为已修复。")
                ok = False
            elif not any(_f(a.get("slTriggerPx")) for a in after if a.get("posSide") == side):
                log(f"[{inst_id}] 补挂后复查：止损腿缺，疑似 OKX 拒单，下轮重试。")
                ok = False
            else:
                # r3.2 审查修正：有段被交易所拒了（CLI 退出码也可能是 0）时，挂上的几段马上按持仓重分，整笔仓当场就盖满
                _resize_sl_legs(inst_id, side, p["pos"], lot_sz, _our_sls(after, inst_id, side), log)
        elif not ok:
            log(f"[{inst_id}] 补挂后复查：止损{'在' if ok_sl_cmd else '缺'}、"
                f"止盈{'在' if ok_tp_place else '缺'}，下轮重试。")
        if ok:
            fixed.append(side)
            saved[key] = _new_rec(inst_id, side, p, {"sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3, "stages": stages},
                                  sz=max(_f(rec0.get("sz")) or 0, p["pos"]),   # 开仓张数（只增不减）
                                  stages_placed=bool(stages_ok) or not stages,   # r3.2 分段
                                  tp_done=tp_done, breakeven=bool(rec0.get("breakeven")),
                                  locked=bool(rec0.get("locked")),
                                  **{k: rec0[k] for k in ("runner", "runner_atr", "runner_edge", "runner_stop",
                                                          "runner_stopped", "risk0", "peak", "peak_ts")
                                     if k in rec0})   # r3.6 / r3.11 / r3.18 审查修正：区间转趋势、浮盈保护、强趋势末段跟踪的记录不丢
        else:
            log(f"[{inst_id}] {side} 仓保护单补挂失败，下轮重试。")
    if fixed or recorded:
        state["positions"] = saved
        save_state(state)
    # 清掉已平仓的 state 记录
    live_keys = {f"{inst_id}|{p['posSide']}" for p in positions}
    stale = [k for k in saved if k.startswith(inst_id + "|") and k not in live_keys]
    if stale:
        for k in stale:
            saved.pop(k, None)
        state["positions"] = saved
        save_state(state)
    # 清掉过期的下单计划（限价单 120 分钟过期撤单，计划留 6 小时足够）
    try:
        plans = state.get("plans") or {}
        now_ts = time.time()
        stale_plans = []
        for pk, pv in plans.items():
            if not isinstance(pv, dict) or pv.get("instId") != inst_id:
                continue
            try:
                placed_ts = time.mktime(time.strptime(
                    pv.get("placed_at", ""), "%Y-%m-%d %H:%M:%S"))
            except Exception:
                placed_ts = 0
            if now_ts - placed_ts > 6 * 3600 and not _range_keeps_plan(pv):
                stale_plans.append(pk)
        if stale_plans:
            for pk in stale_plans:
                plans.pop(pk, None)
            state["plans"] = plans
            save_state(state)
    except Exception:
        pass
    return fixed


def _range_keeps_plan(pv: dict) -> bool:
    """这条下单计划是不是区间系统还挂着或已成交的单的（r3.1 审查修正：区间单周末可能挂好几个小时，
    计划过 6 小时被清掉后，附带的止损认不出、止盈会按兜底价挂）。读不到区间状态时按不是。"""
    try:
        rs = json.loads((BASE / "range_state.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    st = rs.get(pv.get("instId")) if isinstance(rs, dict) else None
    if not isinstance(st, dict):
        return False
    entry = _f(pv.get("entry"))
    side = pv.get("posSide")
    orders = (st.get("orders") or {}).get(side)   # r3.23：每边 orders 是各档 list（兼容旧单 dict）
    cands = list(orders) if isinstance(orders, list) else ([orders] if orders else [])
    filled = (st.get("filled") or {}).get(side)
    if filled:
        cands.append(filled)
    for rec in cands:
        px = _f((rec or {}).get("px")) or _f((rec or {}).get("entry"))
        if entry and px and abs(entry - px) <= max(abs(px) * 1e-6, 1e-9):
            return True
    return False


def _matches_recorded_sl(inst_id: str, side: str, sl_px) -> bool:
    """止损价是否就是记录在案的这笔单的止损（下单计划 plans 或已保护记录 positions）。
    r2.9：条件触发单附带的止损，创建时间可能早于开仓时间（随触发单一起创建），不能当成旧仓的单撤掉。"""
    sl_px = _f(sl_px)
    if not sl_px:
        return False
    state = load_state()
    cands = list((state.get("plans") or {}).values()) + [(state.get("positions") or {}).get(f"{inst_id}|{side}")]
    for pv in cands:
        if isinstance(pv, dict) and pv.get("instId") == inst_id and pv.get("posSide") == side:
            s = _f(pv.get("sl"))
            if s and abs(s - sl_px) <= max(abs(sl_px) * 0.0005, 1e-9):
                return True
    return False


# ── 系统单 / 手动单（2026-11-30 r3.0，用户定“防护只管系统单，不碰我手动单”）────────────────────────────
# okx-trade-cli 给它下的每张单（普通单、算法单）都带 tag=CLI（CLI 源码 buildLoadProfileOptions 的 sourceTag），
# 用户在 OKX App 里下的单不带。挂单按 tag 认；仓位按开仓成交的 tag 认（成交记录里也有 tag）；系统确认自己的
# 触发单 / 区间单成交时还会记进 state 的 owned（触发单触发后交易所下的那张单不一定带 tag）；成交记录里看不到
# 这笔仓（太久远或查询失败）时按下单计划认。认不出是系统的，一律当手动单不碰。
SYSTEM_TAG = "CLI"
_FILLS_CACHE: dict = {}


def is_system_order(o: dict) -> bool:
    """挂单 / 算法单是不是系统下的：tag=CLI 是；tag 是别的（含空字符串）就是手动；没有 tag 字段按系统（兼容）。"""
    tag = (o or {}).get("tag")
    return tag is None or tag == SYSTEM_TAG


def _recent_fills(inst_id: str):
    """该标的最近的成交（OKX 默认近 3 天、最多 100 条），每个周期进程只查一次；查询失败返回 None。"""
    if inst_id not in _FILLS_CACHE:
        _FILLS_CACHE[inst_id] = _ok_rows(_okx_json("swap", "fills", "--instId", inst_id))
    return _FILLS_CACHE[inst_id]


def mark_owned(inst_id: str, side: str, c_time, source: str, sz=None, entry_order_ids=None):
    """记下“这笔仓是系统开的”（周期确认自己的触发单 / 区间单成交时调用），按开仓时间认仓位。
    r3.2 审查修正：sz（顺势单成交时的张数）给了就记下，之后仓位比它大（用户往系统仓里加了仓）按手动仓处理。"""
    state = load_state()
    owned = state.get("owned") or {}
    owned[f"{inst_id}|{side}"] = {"cTime": _f(c_time), "source": source,
                                  "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if source == "market":
        for plan in (state.get("plans") or {}).values():
            if (isinstance(plan, dict) and plan.get("instId") == inst_id and plan.get("posSide") == side
                    and _f(plan.get("cTime")) == _f(c_time) and plan.get("market_order_id")):
                owned[f"{inst_id}|{side}"]["market_order_id"] = str(plan["market_order_id"])
                break
    if _f(sz):
        owned[f"{inst_id}|{side}"]["sz"] = _f(sz)
    if entry_order_ids:
        owned[f"{inst_id}|{side}"]["entry_order_ids"] = list(entry_order_ids)
    state["owned"] = owned
    # r3.2.2（用户 2026-11-30“熔断只算系统的”）：另记一份不覆盖的系统仓日志（owned 每个方向只留最新一笔），留 7 天
    olog = [x for x in (state.get("owned_log") or []) if isinstance(x, dict)]
    olog.append({"inst": inst_id, "side": side, "cTime": _f(c_time), "source": source})
    cutoff = (time.time() - 7 * 86400) * 1000
    state["owned_log"] = [x for x in olog if (_f(x.get("cTime")) or 0) >= cutoff][-500:]
    save_state(state)


def mark_mixed(inst_id: str, side: str, c_time):
    """记下“这笔仓混了手动单”（系统的区间单成交并进了用户同方向的手动仓，r3.1 复审修正）：防护按手动单处理，
    一律不碰（系统那部分有下单时附带的止损兜着）。按开仓时间认仓位。"""
    state = load_state()
    mixed = state.get("mixed") or {}
    mixed[f"{inst_id}|{side}"] = {"cTime": _f(c_time), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    state["mixed"] = mixed
    save_state(state)


def _range_unresolved(inst_id: str, side):
    """True = known unresolved side, None = snapshot unavailable, False = no pending ownership."""
    from range_order_intent import read_snapshot
    main = BASE / "range_state.json"
    backup = BASE / "range_state.json.lastgood"
    try:
        rs = read_snapshot(main)
        degraded = False
    except (ValueError, OSError) as e:
        if isinstance(e, FileNotFoundError) and not backup.exists() and not (BASE / "range_state.json.intents.sqlite3").exists():
            return False
        degraded = True
        try:
            rs = read_snapshot(backup)
        except (ValueError, OSError):
            return None
    st = rs.get(inst_id) or {}
    if (st.get("orders") or {}).get(side) and side not in (st.get("filled") or {}):
        return True
    return None if degraded else False


def _trigger_pending(inst_id: str, side) -> bool:
    """An unknown entry snapshot cannot establish a position's system ownership."""
    import rule_pending_ledger
    try:
        book = rule_pending_ledger.read(BASE / "rules_pending.json")
    except (OSError, ValueError, AttributeError, TypeError):
        return True
    if inst_id not in book:
        return False
    st = book[inst_id]
    recorded_side = st.get("side")
    if recorded_side not in ("long", "short"):
        return True
    if recorded_side != side:
        return False
    return bool(st.get("algo_id") or st.get("trigger_client_id") or st.get("market_client_id")
                or not rule_pending_ledger.poll_ready(st))


def _plan_matches(inst_id: str, side: str, avg_px) -> bool:
    """有没有系统下单时记的计划对得上这笔仓（入场价离均价 0.5% 内，同 attach_missing_oco 取计划的规则）。"""
    if not avg_px:
        return False
    for pv in (load_state().get("plans") or {}).values():
        if isinstance(pv, dict) and not pv.get("market_order_id") and pv.get("instId") == inst_id and pv.get("posSide") == side:
            e = _f(pv.get("entry"))
            if e and abs(e - avg_px) / avg_px <= 0.005:
                return True
    return False


def _ours_algo(a: dict, inst_id: str, side) -> bool:
    """算法单是不是系统的：tag=CLI（或没有 tag 字段），或者止损价就是系统下单计划的止损（交易所按 attachAlgoOrds
    建的附带止损不一定带 tag）。用户自己挂的止损止盈两样都不满足。"""
    if is_system_order(a):
        return True
    return bool(_f(a.get("slTriggerPx"))) and _matches_recorded_sl(inst_id, side, a.get("slTriggerPx"))


OWNERSHIP_CTIME_SLOP_MS = 5000


def _order_owner_after_claim(inst, side, ctime, order_ids):
    # An equal size can contain a later manual add after a partial close. Require
    # the opening execution and account-wide fills in the same position lifetime.
    # OKX position cTime may lag the first opening fillTime by 1ms..5000ms.
    fills = _recent_fills(inst)
    if not fills:
        return "unknown"
    open_side = "buy" if side == "long" else "sell"
    oldest = None
    own_times = []
    open_fills = []
    for f in fills:
        if not isinstance(f, dict) or f.get("instId") != inst:
            return "unknown"
        when = _f(f.get("fillTime")) or _f(f.get("ts"))
        if not when:
            return "unknown"
        oldest = min(oldest, when) if oldest is not None else when
        if f.get("posSide") != side or f.get("side") != open_side:
            continue
        open_fills.append((when, f.get("ordId")))
        if f.get("ordId") and str(f["ordId"]) in order_ids and when <= ctime:
            own_times.append(when)
    if not own_times:
        return "unknown"
    first_own = min(own_times)
    if not (0 <= ctime - first_own <= OWNERSHIP_CTIME_SLOP_MS):
        return "unknown"
    life_start = min(ctime, first_own)
    for when, oid in open_fills:
        if when < life_start:
            continue
        if not oid:
            return "unknown"
        if str(oid) not in order_ids:
            return "manual"
    if len(fills) >= 100 and oldest >= life_start:
        return "unknown"
    return "system"


def position_owner(inst_id: str, p: dict) -> str:
    """这笔仓是谁开的：\"system\" / \"manual\" / \"unknown\"。顺序：周期记的 owned（开仓时间对得上）→ 开仓成交的
    tag（有 CLI 就是系统；全是别的 tag 就是手动）→ 成交记录里看不到这笔仓（太久远）时按下单计划。
    成交记录查询失败返回 unknown：防护这一轮对它什么都不做，下一轮再判断（r3.1 审查修正：原来退回按计划认，
    会把价位贴着系统计划的手动仓认成系统仓）。"""
    side = p.get("posSide")
    c_time = _f(p.get("cTime"))
    state = load_state()
    mix = (state.get("mixed") or {}).get(f"{inst_id}|{side}") or {}
    if c_time and _f(mix.get("cTime")) and abs(_f(mix.get("cTime")) - c_time) <= 5000:
        return "manual"   # 混了手动单的仓：按手动单处理，不碰（r3.1 复审修正）
    range_pending = _range_unresolved(inst_id, side)
    if range_pending is True:
        return "unknown"   # 区间系统在这个方向有单、还没认领成交：这一轮不碰（可能混了手动单，等区间系统先判断）
    rec = (state.get("owned") or {}).get(f"{inst_id}|{side}") or {}
    pending = _trigger_pending(inst_id, side)
    entry_ids = rec.get("entry_order_ids") or ([str(rec["market_order_id"])] if rec.get("market_order_id") else [])
    exact = pending or range_pending is None or rec.get("source") == "market" or bool(entry_ids)
    if c_time and _f(rec.get("cTime")) and abs(_f(rec.get("cTime")) - c_time) <= (0 if exact else 5000):
        # r3.2 审查修正：顺势单成交后仓位只会变小（止盈 / 止损段）；变大说明用户往里加了仓，按手动仓处理，整笔不碰
        size_limit = (_f(rec.get("sz")) or 0) * (1 if rec.get("source") == "market" or entry_ids else 1.001)
        if size_limit and (_f(p.get("pos")) or 0) > size_limit + 1e-12:
            return "manual"
        if entry_ids:
            return _order_owner_after_claim(inst_id, side, c_time, entry_ids)
        return "system"
    if pending or range_pending is None:
        return "unknown"   # 查询未决：同价计划或其他 tag=CLI 的开仓不能代替关联子单的成交记录
    fills = _recent_fills(inst_id)
    if fills is None:
        return "unknown"
    if fills:
        open_side = "buy" if side == "long" else "sell"
        opening = [f for f in fills if isinstance(f, dict) and f.get("posSide") == side
                   and f.get("instId", inst_id) == inst_id
                   and f.get("side") == open_side
                   and (not c_time or (_f(f.get("fillTime")) or _f(f.get("ts")) or 0)
                       >= c_time - (0 if rec.get("source") == "market" or entry_ids else OWNERSHIP_CTIME_SLOP_MS))]
        if any(f.get("tag") == SYSTEM_TAG for f in opening):
            return "system"
        if any(isinstance(f.get("tag"), str) for f in opening):
            return "manual"
    if entry_ids:
        return "unknown"  # a closed position's entry IDs and price plan cannot identify a later opening
    return "system" if _plan_matches(inst_id, side, _f(p.get("avgPx"))) else "manual"


# ── 分段止损 / 止盈（r3.2）─────────────────────────────────────────────────────────────────────
# 用户 2026-11-30：“止损还是分三段吧”“保留三段碰价就平，但是这三段应该是根据实际情况动态的”“止盈也是分段的吧，
# 保证盈利最大化和安全性”。止损几段（交易所条件单，碰价就平）平分持仓、结构止损拿余数；止盈几段同样平分。
# TP1 成交后止损移到入场价、只留一段；TP2 成交后止损移到 TP1（protect_profits）。

def _rec_for(rec, p: dict) -> dict:
    """state 里这个方向的记录是不是当前这笔仓的（r3.2 审查修正：旧仓保本 / 锁利后的记录不能套到同价位的新仓上）。
    记了开仓时间（ctime）就按开仓时间认（差 5 秒内）；没记的（r3.2 之前的记录）按入场价离均价 2% 内认。
    不是就返回空字典（当新仓处理）。"""
    if not isinstance(rec, dict) or not rec:
        return {}
    c_rec, c_now = _f(rec.get("ctime")), _f(p.get("cTime"))
    if c_rec and c_now:
        return rec if abs(c_rec - c_now) <= 5000 else {}
    e, avg = _f(rec.get("entry")), _f(p.get("avgPx"))
    if e and avg and abs(e - avg) / avg > 0.02:
        return {}
    return rec


def _new_rec(inst_id: str, side: str, p: dict, cand: dict, **extra) -> dict:
    """新写一条保护记录（r3.2）：价位来自下单计划 / 补挂时用的价位，记下开仓时间。"""
    rec = {"instId": inst_id, "posSide": side, "sz": p["pos"], "entry": p["avgPx"], "ctime": p.get("cTime"),
           "sl": cand.get("sl"), "tp1": cand.get("tp1"), "tp2": cand.get("tp2"), "tp3": cand.get("tp3"),
           "stages": list(cand.get("stages") or []), "stages_placed": False, "tp_done": 0,
           "breakeven": False, "locked": False, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec.update(extra)
    return rec


def _sl_sorted(sls: list, side: str) -> list:
    """止损单按离入场价由近到远排（多：价高的近；空：价低的近），最后一张是结构止损。"""
    return sorted(sls, key=lambda a: _f(a.get("slTriggerPx")) or 0, reverse=(side == "long"))


def _resize_sl_legs(inst_id: str, side: str, pos: float, lot_sz, sls: list, log):
    """系统的几段止损按当前持仓重分张数：离入场价近的几段各一份、结构止损（最远那张）拿余数；持仓小到分不出
    那么多段时撤掉多出来的内段（留离入场价近的和结构止损）。只有一张时它跟随全部持仓。没有 lot 信息又有多张时不动。"""
    if not sls:
        return
    if len(sls) > 1 and not lot_sz:
        log(f"[{inst_id}] {side} 仓有 {len(sls)} 段止损但没有 lot 信息，本轮不重分张数。")
        return
    from pa_agent_bridge_live_soxl import stage_sizes
    sls = _sl_sorted(sls, side)
    sizes = stage_sizes(pos, len(sls), lot_sz) if len(sls) > 1 else [pos]
    inner, structural = sls[:-1], sls[-1]
    keep = inner[:len(sizes) - 1] + [structural]
    for a in inner[len(sizes) - 1:]:
        ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(a.get("algoId")))
        log(f"[{inst_id}] 撤多余的止损段 {a.get('algoId')} @ {a.get('slTriggerPx')}（持仓 {pos} 张分不出那么多段）"
            + ("" if ok else f"：失败 {out[-120:]}"))
    for a, tgt in zip(keep, sizes):
        cur = _f(a.get("sz")) or 0
        if abs(cur - tgt) > 1e-9:
            # algo amend 必须用 --instId 旗标（2026-11-28 06:15 修复）
            ok, out = _okx("swap", "algo", "amend", "--instId", inst_id,
                           "--algoId", str(a.get("algoId")), "--newSz", str(tgt))
            if ok:
                log(f"[{inst_id}] 止损单 {a.get('algoId')} @ {a.get('slTriggerPx')} 张数 {cur} -> {tgt}（跟随持仓）")
            else:
                log(f"[{inst_id}] 止损单改张数失败 {a.get('algoId')}：{out[-200:]}")


def _stages_fit(inst_id: str, side: str, p: dict, stages, side_algos: list, lot_sz) -> bool:
    """还缺的前两段止损按现在的持仓分不分得出（r3.2 审查修正：分不出时先不动，等仓位长大再补，不当成补完）。"""
    from pa_agent_bridge_live_soxl import stage_sizes
    mine = _our_sls(side_algos, inst_id, side)
    have = [_f(a.get("slTriggerPx")) for a in mine]
    todo = [s for s in (stages or []) if _f(s) and not any(abs(_f(s) - h) <= max(abs(_f(s)) * 1e-6, 1e-9) for h in have)]
    if not todo or not lot_sz:
        return bool(todo)
    return len(stage_sizes(p["pos"], len(mine) + len(todo), lot_sz)) > len(mine)


def _our_sls(algos: list, inst_id: str, side: str) -> list:
    return [a for a in algos or [] if a.get("posSide") == side and _f(a.get("slTriggerPx"))
            and _ours_algo(a, inst_id, side)]


def _add_sl_stages(inst_id: str, side: str, p: dict, stages: list, lot_sz, log, live) -> bool:
    """补上前两段止损：触发单 / 区间单成交时交易所只挂了附带的结构止损（全仓）。现价已经越过的段不补（交易所会拒）；
    持仓太小分不出那么多段时只补离入场价近的。补完按分段重分张数。返回分段是不是已经处理完（补上或不用补）。"""
    from pa_agent_bridge_live_soxl import run_cmd, build_sl_algo_cmd, stage_sizes
    if live is None:
        log(f"[{inst_id}] 拿不到现价，分段止损下一轮再补。")
        return False
    algos_now = active_algos(inst_id)
    if algos_now is None:
        return False
    mine = _our_sls(algos_now, inst_id, side)
    if not mine:
        return False   # 连结构止损都不在：交给补挂（下一轮按分段整套挂）
    long = side == "long"
    have = [_f(a.get("slTriggerPx")) for a in mine]
    todo = [s for s in stages if not any(abs(s - h) <= max(abs(s) * 1e-6, 1e-9) for h in have)]
    passed = [s for s in todo if not ((s < live) if long else (s > live))]
    if passed:
        log(f"[{inst_id}] {side} 仓现价 {live} 已越过分段止损 {passed}，这几段不补（交易所会拒）。")
    todo = [s for s in todo if s not in passed]
    if not todo:
        return True
    fit = len(stage_sizes(p["pos"], len(mine) + len(todo), lot_sz)) - len(mine) if lot_sz else 0
    if fit <= 0:
        return False   # r3.2 审查修正：持仓太小分不出段——不算补完，仓位长大后再补
    todo = todo[:fit]
    part = stage_sizes(p["pos"], len(mine) + len(todo), lot_sz)[0]
    for s in todo:
        run_cmd(build_sl_algo_cmd(inst_id, side, s, part))
    after = active_algos(inst_id)
    if after is None:
        return False
    mine2 = _our_sls(after, inst_id, side)
    _resize_sl_legs(inst_id, side, p["pos"], lot_sz, mine2, log)
    got = [_f(a.get("slTriggerPx")) for a in mine2]
    missing = [s for s in todo if not any(abs(s - h) <= max(abs(s) * 1e-6, 1e-9) for h in got)]
    if missing:
        log(f"[{inst_id}] {side} 仓分段止损 {missing} 没挂上，下一轮再补。")
        return False
    log(f"[{inst_id}] {side} 仓补上分段止损 {todo}（连结构止损共 {len(mine2)} 段，碰价就平）")
    return True


def _tp_done(inst_id: str, side: str, p: dict, rec: dict):
    """这笔仓成交过几段止盈：开仓以来这个方向的平仓成交里，成交价到过 TP1 / TP2 / TP3 的段数（容差 0.05%）。
    只增不减（记录里的 tp_done 是下限）；查不到成交记录返回 None。"""
    tps = [x for x in (_f(rec.get("tp1")), _f(rec.get("tp2")), _f(rec.get("tp3"))) if x]
    before = int(rec.get("tp_done") or 0)
    if not tps:
        return before
    fills = _recent_fills(inst_id)
    if fills is None:
        return None
    long = side == "long"
    c_time = _f(p.get("cTime")) or 0
    close_side = "sell" if long else "buy"
    pxs = [_f(f.get("fillPx") or f.get("px")) for f in fills
           if isinstance(f, dict) and f.get("posSide") == side and f.get("side") == close_side
           and f.get("instId", inst_id) == inst_id and (_f(f.get("ts")) or 0) >= c_time - 2000]
    pxs = [x for x in pxs if x]
    done = 0
    if pxs:
        best = max(pxs) if long else min(pxs)
        prev = _f(rec.get("entry")) or _f(p.get("avgPx")) or tps[0]
        for i, tp in enumerate(tps):
            # r3.2 审查修正：条件单止盈（触发后市价成交）会有滑点，0.05% 太紧；放宽到和前一档（TP1 是入场价）距离的
            # 四分之一——多单在入场价上方的平仓不会是止损段（分段止损都在入场价下方），各档之间也不会混
            tol = max(abs(tp) * 0.0005, 0.25 * abs(tp - prev))
            if (best >= tp - tol) if long else (best <= tp + tol):
                done = i + 1
            prev = tp
    return max(done, before)


def reconcile_algos(inst_id: str, log, lot_sz: float | None = None):
    """每轮对账：撤掉没有对应持仓的算法单；止损单和止盈单的张数跟随当前持仓张数。
    （TP1 成交一半后，止损单要从全仓改成剩余张数，否则触发时可能因超仓被拒；
    2026-11-28 复查 H2：TP 腿也要跟随——部分成交/分批成交会让 TP 腿长期超额或不足，
    超额的 reduce-only 单在触发时可能被拒，等于止盈在最需要的那一刻失灵。）
    查询失败（None）时整轮跳过：查不到持仓绝不能当成无仓位，否则会把
    所有保护单都当成孤儿撤掉——2026-11-28 复查发现的同类缺陷。
    lot_sz 不传时只跟随止损单张数，不碰止盈单（算不出 lot 对齐的一半）。"""
    pos_list = open_positions(inst_id)
    if pos_list is None:
        log(f"[{inst_id}] 查持仓失败，跳过本轮保护单对账。")
        return
    positions = {p["posSide"]: p for p in pos_list}
    # r3.0：用户手动开的仓整个方向都不管——止盈止损不撤、不改张数（哪怕是以前系统补挂的）
    owners = {s: position_owner(inst_id, p) for s, p in positions.items()}
    manual_sides = {s for s, o in owners.items() if o != "system"}   # 含认不出的
    pending_empty = {s for s in ("long", "short") if s not in positions and _trigger_pending(inst_id, s)}
    algos = active_algos(inst_id)
    if algos is None:
        log(f"[{inst_id}] 查算法单失败，跳过本轮保护单对账。")
        return
    from pa_agent_bridge_live_soxl import tp_limit_orders, place_tp_legs
    # r2.4：止盈限价挂单不在算法单里，要单独对账。查不到挂单时只跳过挂单这部分，算法单照常对账。
    orders_all = _ok_rows(_okx_json("swap", "orders", "--instId", inst_id))
    if orders_all is None:
        log(f"[{inst_id}] 查挂单失败，本轮不对账止盈挂单（算法单照常）。")
    cancelled_ids = set()
    if orders_all is not None:
        for side_any in ("long", "short"):
            if side_any in pending_empty:
                continue   # 子单可能已成交但持仓尚不可见，其止盈单仍要保留
            for o in tp_limit_orders(orders_all, side_any):
                if not is_system_order(o) or (side_any in manual_sides and owners.get(side_any) != "manual"):
                    continue   # r3.0：用户自己挂的单不碰；认不出的方向这一轮不动
                # r3.6 审查修正：用户新开的手动仓上，系统上一笔仓留下的止盈挂单（早于这笔仓开仓）也当孤儿撤
                why = None
                if side_any not in positions:
                    why = f"{side_any} 已无持仓"
                else:
                    o_time, p_time = _f(o.get("cTime")), _f(positions[side_any].get("cTime"))
                    if o_time and p_time and o_time < p_time:
                        why = f"{side_any} 已是新仓，挂单早于开仓时间"
                if why:
                    ok, out = _okx("swap", "cancel", inst_id, "--ordId", str(o.get("ordId")))
                    if ok:
                        cancelled_ids.add(str(o.get("ordId")))
                        log(f"[{inst_id}] 撤孤儿止盈挂单 {o.get('ordId')} @ {o.get('px')}（{why}）")
                    else:
                        log(f"[{inst_id}] 撤孤儿止盈挂单失败 {o.get('ordId')}：{out[-200:]}")
    mg_ids = {str((v or {}).get("algoId")) for v in (load_state().get("manual_guard") or {}).values()}
    for a in algos:
        side = a.get("posSide")
        if side in pending_empty:
            continue   # 入场与持仓两个查询异步，暂不把附带止损当作孤儿
        if side in manual_sides:
            # r3.6 审查修正：用户新开的手动仓上，系统上一笔仓留下的保护单（系统下的、早于这笔仓开仓、又不是记录在案的止损、
            # 也不是手动仓那张系统止损）撤掉；用户自己的、手动仓那张、混合仓里区间单附带的止损都不碰
            a_time, p_time = _f(a.get("cTime")), _f(positions[side].get("cTime")) if side in positions else None
            if (owners.get(side) == "manual" and is_system_order(a) and a_time and p_time and a_time < p_time - 5000
                    and str(a.get("algoId")) not in mg_ids
                    and not (_f(a.get("slTriggerPx")) and _matches_recorded_sl(inst_id, side, a.get("slTriggerPx")))):
                ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(a.get("algoId")))
                log(f"[{inst_id}] 撤掉系统上一笔仓留在你新手动{side}仓上的保护单 {a.get('algoId')}"
                    + ("" if ok else f"：失败 {out[-120:]}"))
            continue
        if side not in positions and not is_system_order(a):
            # P1-5（r3.24 审计）：无持仓方向的孤儿算法单，只认 CLI tag（确系系统下的）才往下撤；仅靠止损价巧合匹配
            # 残留计划（原 _ours_algo 的 _matches_recorded_sl 分支）不足以判系统所有权——用户手动止损价若恰好与 6h 内
            # 残留计划相差 ≤0.05% 会被误撤，违反"绝不碰手动单"。宁可留下无害的游离系统止损（无持仓不会成交）。
            continue
        if side not in positions:
            # 2026-11-28 06:15 修复：algo cancel 必须用 --instId 旗标，
            # 位置参数会被忽略，OKX 报 50014，导致平仓后 TP1/TP2 孤儿单撤不掉。
            ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id,
                           "--algoId", str(a.get("algoId")))
            if ok:
                log(f"[{inst_id}] 撤孤儿保护单 {a.get('algoId')}（{side} 已无持仓）")
            else:
                log(f"[{inst_id}] 撤孤儿保护单失败 {a.get('algoId')}：{out[-200:]}")
            continue
        # 同方向已有新仓时，旧仓的止盈单会冒充新仓的保护单（2026-11-28 13:04：
        # 止损后新开的 SOXL 多单差点被上一单的 TP 36.42/36.58 吃掉，当时是手动撤的，
        # 代码一直没修）。算法单创建时间早于持仓开仓时间的，不属于这笔仓位，撤掉。
        p = positions[side]
        a_time = _f(a.get("cTime"))
        p_time = _f(p.get("cTime"))
        if a_time and p_time and a_time < p_time:
            if _f(a.get("slTriggerPx")) and _matches_recorded_sl(inst_id, side, a.get("slTriggerPx")):
                continue  # r2.9：触发单附带的止损（价位与这笔单的计划一致），不是旧仓的单
            ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id,
                           "--algoId", str(a.get("algoId")))
            if ok:
                log(f"[{inst_id}] 撤旧仓保护单 {a.get('algoId')}（{side} 已是新仓，"
                    f"算法单创建时间早于开仓时间）")
            else:
                log(f"[{inst_id}] 撤旧仓保护单失败 {a.get('algoId')}：{out[-200:]}")
    for side, p in positions.items():
        if side in manual_sides:
            continue
        algos_now = active_algos(inst_id)
        if algos_now is None:
            log(f"[{inst_id}] 查算法单失败，跳过止损张数跟随。")
            return
        # P1-1（r3.24 审计）：已保本 / 锁利的方向，先撤掉比记录止损更松（更靠亏损侧）的残留止损段——否则 protect 撤段
        # 失败留下的旧亏损段会被下面的 _resize_sl_legs 当"结构止损"分走大部分持仓、把保本放松回亏损价。
        _rec_be = (load_state().get("positions") or {}).get(f"{inst_id}|{side}") or {}
        be_sl = _f(_rec_be.get("sl")) if (_rec_be.get("breakeven") or _rec_be.get("locked")) else None
        if be_sl is not None:
            long = side == "long"
            stale = [a for a in _our_sls(algos_now, inst_id, side) if _f(a.get("slTriggerPx")) is not None
                     and ((_f(a.get("slTriggerPx")) < be_sl - 1e-9) if long else (_f(a.get("slTriggerPx")) > be_sl + 1e-9))]
            for a in stale:
                ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(a.get("algoId")))
                log(f"[{inst_id}] {side} 已保本，撤掉更松的残留止损段 {a.get('algoId')} @ {a.get('slTriggerPx')}"
                    + ("" if ok else f"：失败 {out[-120:]}"))
            if stale:
                algos_now = active_algos(inst_id)
                if algos_now is None:
                    log(f"[{inst_id}] 查算法单失败，跳过止损张数跟随。")
                    return
        # r3.2：止损可能分了几段（碰价就平）——几段合起来等于持仓：内段各一份、结构止损拿余数；
        # 只有一张时跟随全部持仓（原来的做法）
        _resize_sl_legs(inst_id, side, p["pos"], lot_sz, _our_sls(algos_now, inst_id, side), log)
        # r2.4：止盈是限价挂单时，按“止盈腿合计剩余张数 = 持仓张数”对账。限价单会部分成交，
        # 不能像条件单那样逐腿按一半改；合计对不上（持仓因分批成交长大、或被别的单减小）才整体重挂：
        # 撤掉这一方向的全部止盈腿（限价和条件单），按原价位用当前持仓重新分两腿挂。
        lim = []
        if orders_all is not None and lot_sz:
            lim = [o for o in tp_limit_orders(orders_all, side)
                   if str(o.get("ordId")) not in cancelled_ids and is_system_order(o)]
        if lim:
            tp_algos = [x for x in algos_now if x.get("posSide") == side and _f(x.get("tpTriggerPx"))
                        and is_system_order(x)]
            remaining = sum(max(0.0, (_f(o.get("sz")) or 0) - (_f(o.get("accFillSz")) or 0)) for o in lim) \
                + sum(_f(x.get("sz")) or 0 for x in tp_algos)
            _rec = _rec_for((load_state().get("positions") or {}).get(f"{inst_id}|{side}"), p)
            # r3.26.1（#4）：runner 单给末段留固定尾仓——止盈只覆盖「持仓 − 尾仓」，差额判定也按它。否则对账每轮看到
            # 「止盈腿 < 持仓」就把尾仓当差额重分成满仓两段、末段永远留不住（r3.18"让利润跑"从没真生效）。尾仓按原始
            # 开仓张数（rec.sz，只增不减）固定、不随持仓缩小重算，每轮口径一致。非 runner tail=0、行为与原来完全一样。
            from pa_agent_bridge_live_soxl import split_tps as _split_tps, runner_tail_lots as _tail_lots
            # 只对 r3.18 的 ATR 跟踪 runner（runner_atr 且无 tp3）留尾仓；r3.6 区间转趋势 runner（有 tp3）不留
            _atr_runner = bool(_rec.get("runner") and _rec.get("runner_atr") and not _f(_rec.get("tp3")))
            tail = _tail_lots(max(_f(_rec.get("sz")) or 0, p["pos"]), lot_sz, _atr_runner)
            tp_cover = max(0.0, round(p["pos"] - tail, 8))
            if abs(remaining - tp_cover) > max(lot_sz * 0.5, 1e-9):
                prices = sorted({_f(o.get("px")) for o in lim if _f(o.get("px"))}
                                | {_f(x.get("tpTriggerPx")) for x in tp_algos},
                                reverse=(side == "short"))[:3]  # TP1 在前（离入场近的价格）；r3.2 最多三段
                # r3.2 审查修正：有这笔仓的记录时按计划的 TP1–TP3 重挂（去掉已成交的段），不只用现存腿的价位
                # （持仓小时只挂得出一段，长大后要把后面几段补回来）
                _plan_tps = [x for x in (_f(_rec.get("tp1")), _f(_rec.get("tp2")), _f(_rec.get("tp3"))) if x]
                if _plan_tps[int(_rec.get("tp_done") or 0):]:
                    prices = _plan_tps[int(_rec.get("tp_done") or 0):]
                log(f"[{inst_id}] {side} 仓止盈腿合计 {remaining} 张、持仓 {p['pos']} 张"
                    + (f"（留尾仓 {tail}、止盈覆盖 {tp_cover}）" if tail else "") + f"，按原价位 {prices} 重挂。")
                cancelled_all = True
                for o in lim:
                    ok, out = _okx("swap", "cancel", inst_id, "--ordId", str(o.get("ordId")))
                    cancelled_all = cancelled_all and ok
                for x in tp_algos:
                    ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(x.get("algoId")))
                    cancelled_all = cancelled_all and ok
                if cancelled_all and prices and tp_cover > 0:
                    levels = _split_tps(tp_cover, prices, lot_sz)   # r3.2：几段平分，分不出时只留近的；r3.26.1：只分「持仓−尾仓」
                    ok_tp, how = place_tp_legs(inst_id, side, levels)
                    log(f"[{inst_id}] {side} 仓止盈重挂：{how if ok_tp else '未完成，下轮裸仓检查补挂'}")
                elif cancelled_all and tp_cover <= 0:
                    log(f"[{inst_id}] {side} 仓已到末段尾仓 {p['pos']} 张，撤掉固定止盈、交给 ATR 跟踪（r3.18）。")
                elif not cancelled_all:
                    log(f"[{inst_id}] {side} 仓止盈腿撤单有失败，本轮不重挂，下轮再对账。")
            continue  # 有限价止盈腿时不走下面条件单的逐腿跟随
        # TP 腿张数跟随（2026-11-28 复查 H2）：TP1 = 当前持仓一半，TP2 = 剩下的一半；
        # 只剩一条 TP 腿时（TP1 已成交）把它改成全部剩余持仓。TP 腿价格不动，只改张数。
        if lot_sz:
            from pa_agent_bridge_live_soxl import stage_sizes as _stage_sizes
            tp_list = sorted(
                [x for x in algos_now
                 if x.get("posSide") == side and _f(x.get("tpTriggerPx")) and is_system_order(x)],
                key=lambda a: _f(a.get("tpTriggerPx")),
                reverse=(side == "short"))  # TP1 在前（离入场近的价格）
            # r3.2：最多三段，平分持仓、最远那段拿余数；分不出那么多段时多出来的（远的）撤掉
            targets = _stage_sizes(p["pos"], min(len(tp_list), 3), lot_sz) if tp_list else []
            for a, tgt in zip(tp_list, targets):
                cur = _f(a.get("sz")) or 0
                if abs(cur - tgt) > 1e-9:
                    ok, out = _okx("swap", "algo", "amend", "--instId", inst_id,
                                   "--algoId", str(a.get("algoId")),
                                   "--newSz", str(tgt))
                    if ok:
                        log(f"[{inst_id}] 止盈单 {a.get('algoId')} 张数 {cur} -> {tgt}（跟随持仓）")
                    else:
                        log(f"[{inst_id}] 止盈单改张数失败 {a.get('algoId')}：{out[-200:]}")
            # 持仓小到分不出两腿时（half <= 0），多余的 TP 腿撤掉，免得超额触发。
            if len(tp_list) > len(targets):
                for a in tp_list[len(targets):]:
                    ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id,
                                   "--algoId", str(a.get("algoId")))
                    if ok:
                        log(f"[{inst_id}] 撤多余止盈单 {a.get('algoId')}（持仓太小，分不出两腿）")
                    else:
                        log(f"[{inst_id}] 撤多余止盈单失败 {a.get('algoId')}：{out[-200:]}")
    # state 张数向上同步（2026-11-28 复查 H2）：限价单分批成交会让持仓长大，
    # state 里记的还是开仓张数，保本/时间止损会用错分母。只向上同步（长大），
    # 不向下（缩小是 TP1 成交，保本判断要的就是原始张数）。
    try:
        state = load_state()
        saved = state.get("positions") or {}
        changed = False
        for side, p in positions.items():
            key = f"{inst_id}|{side}"
            rec = _rec_for(saved.get(key), p)   # r3.2 审查修正：按开仓时间认
            if not rec or side in manual_sides:
                continue  # 旧仓记录套到新仓上，不同步
            if (_f(rec.get("sz")) or 0) < p["pos"]:
                rec["sz"] = p["pos"]
                changed = True
        if changed:
            state["positions"] = saved
            save_state(state)
    except Exception:
        pass


def close_position_market(inst_id: str, pos_side: str, log) -> bool:
    """市价平掉指定方向的全部持仓（反向信号平仓、时间止损共用）。
    --autoCxl 顺手撤掉该仓的 TP/SL 保护单；平完再核对一次持仓是否真的没了。"""
    ok, out = _okx("swap", "close", "--instId", inst_id,
                   "--mgnMode", "isolated", "--posSide", pos_side, "--autoCxl")
    if not ok:
        log(f"[{inst_id}] 市价平仓失败 {pos_side}：{out[-300:]}")
        return False
    time.sleep(2)
    left = open_positions(inst_id)
    if left is None:
        # 核对查询失败：不知道平没平掉，绝不能谎报成功。
        log(f"[{inst_id}] 市价平仓后查持仓失败，无法确认是否平掉，按未平处理。")
        return False
    left = [p for p in left if p["posSide"] == pos_side]
    if left:
        log(f"[{inst_id}] 市价平仓后 {pos_side} 仓还在（{left[0]['pos']} 张），不继续。")
        return False
    log(f"[{inst_id}] 市价平仓 {pos_side} 已成交。")
    return True


def extend_runner(inst_id: str, side: str, tp3: float, edge: float, stop: float, log) -> bool:
    """区间仓顺着强推（r3.6）：把这笔系统仓的 TP3 挪到等距目标 tp3，记下突破点 edge 和突破后的止损 stop
    （protect_profits 用）。TP3 已经成交过或找不到 TP3 那条腿时返回 False。"""
    from pa_agent_bridge_live_soxl import tp_limit_orders
    pos = open_positions(inst_id)
    p = next((q for q in pos or [] if q["posSide"] == side), None)
    if p is None or position_owner(inst_id, p) != "system":
        return False
    state = load_state()
    saved = state.get("positions") or {}
    key = f"{inst_id}|{side}"
    rec = _rec_for(saved.get(key), p)
    old = _f(rec.get("tp3")) if rec else None
    if not old or int(rec.get("tp_done") or 0) >= 3:
        return False
    tol = max(abs(old) * 1e-6, 1e-9)
    orders = _ok_rows(_okx_json("swap", "orders", "--instId", inst_id))
    algos = active_algos(inst_id)
    if orders is None or algos is None:
        return False
    moved = False
    for o in tp_limit_orders(orders, side):
        if is_system_order(o) and abs((_f(o.get("px")) or 0) - old) <= tol:
            ok, out = _okx("swap", "amend", "--instId", inst_id, "--ordId", str(o.get("ordId")), "--newPx", str(tp3))
            log(f"[{inst_id}] {side} 仓 TP3 {old} -> {tp3}（区间转趋势，最后三分之一跟着走）" + ("" if ok else f"：失败 {out[-120:]}"))
            moved = moved or ok
    for a in algos:
        if a.get("posSide") == side and is_system_order(a) and abs((_f(a.get("tpTriggerPx")) or 0) - old) <= tol:
            ok, out = _okx("swap", "algo", "amend", "--instId", inst_id, "--algoId", str(a.get("algoId")),
                           "--newTpTriggerPx", str(tp3), "--newTpOrdPx=-1")
            log(f"[{inst_id}] {side} 仓 TP3（条件单）{old} -> {tp3}" + ("" if ok else f"：失败 {out[-120:]}"))
            moved = moved or ok
    if not moved:
        return False
    rec.update(tp3=tp3, runner=True, runner_edge=edge, runner_stop=stop)
    saved[key] = rec
    state["positions"] = saved
    save_state(state)
    return True


def protect_profits(inst_id: str, log, tick_sz: float | None = None):
    """止盈后移止损（平仓设计 1；r3.2 用户“止盈也是分段的吧，保证盈利最大化和安全性”）：
    TP1 成交后剩下的止损移到入场价（保本）、只留一段；TP2 成交后再移到 TP1（锁住利润）。
    成交了几段止盈按成交记录判断（_tp_done：平仓成交价到过哪一段，只增不减）——r3.2 起止损也分段，
    持仓变小可能是止损段成交，不能再按“张数少了一半”判断。分段止损的几张里留离入场价最远的那张移过去、
    张数改成全部剩余持仓，再撤掉其余几张（先移后撤，任何时候都有止损）。
    移完把 state 里的 sl 改成新止损并记 breakeven / locked，免得裸仓补挂又用回原止损。入场价优先用实际均价 avgPx。"""
    state = load_state()
    saved = state.get("positions") or {}
    changed = False
    positions = open_positions(inst_id)
    if positions is None:
        log(f"[{inst_id}] 查持仓失败，跳过本轮保本移动。")
        return
    for p in positions:
        side = p["posSide"]
        key = f"{inst_id}|{side}"
        rec = _rec_for(saved.get(key), p)   # r3.2 审查修正：按开仓时间认，旧仓的记录不套到新仓上
        if not rec:
            continue   # r3.11：锁利 / 突破保护以后也照样按最高浮盈往上跟（原来到这里就不管了）
        if position_owner(inst_id, p) != "system":
            continue   # r3.0：手动仓不管
        entry = p["avgPx"] or _f(rec.get("entry"))
        if not entry:
            continue
        done = _tp_done(inst_id, side, p, rec)
        if done is None:
            log(f"[{inst_id}] 查成交记录失败，本轮不判断止盈成交了几段（止损不动）。")
            continue
        if done > int(rec.get("tp_done") or 0):
            rec["tp_done"] = done
            changed = True
        tp1 = _f(rec.get("tp1"))
        long = side == "long"
        from brooks_rules import round_to_tick
        # r3.11：保本价加上往返手续费（原来正好是入场价，打回来实际还亏手续费）；按 tick 取整（多往上、空往下，不亏）
        be = entry * (1 + PROFIT_BE_FEE) if long else entry * (1 - PROFIT_BE_FEE)
        be = round_to_tick(be, tick_sz, up=long) if tick_sz else round(be, 10)
        from brooks_rules import macro_trend_3r_profile_enabled
        macro_3r = macro_trend_3r_profile_enabled()
        cands = []
        # r6.2（不推保本双止盈）：macro_trend_3r 下 TP1(2R) 平半仓后保留原结构止损，绝不提早推保本被洗出
        if not macro_3r and done >= 2 and tp1 and not rec.get("locked") \
                and len([x for x in (rec.get("tp1"), rec.get("tp2"), rec.get("tp3")) if _f(x)]) >= 3:
            cands.append((tp1, "锁利"))           # TP2 也成交了（还剩第三段）：止损移到 TP1
        if not macro_3r and done >= 1 and not rec.get("breakeven"):
            cands.append((be, "保本"))            # r3.2 审查修正：锁利那一档现价不允许时退回保本
        # 新止损必须在有效一侧：做多时在现价下方，做空时在现价上方。价格已回到那一侧时 OKX 会拒单（51278，
        # 如 LINK 2026-11-28 11:50 入场 9.225、现价 9.241 时移止损被拒），这次不动、也不记，下轮价格回来再移。
        live = live_price(inst_id)
        if not live:
            # 2026-11-28 复查 L3：拿不到现价时不移（方向有效性无从判断），下轮再试。
            log(f"[{inst_id}] 拿不到现价，跳过本轮止损移动。")
            continue
        edge, rstop = _f(rec.get("runner_edge")), _f(rec.get("runner_stop"))
        if rec.get("runner") and not rec.get("runner_stopped") and edge and rstop \
                and ((live > edge) if long else (live < edge)):
            cands.insert(0, (rstop, "突破保护"))   # r3.6：真突破后止损挪到突破点往回 10% 区间高度（比锁利、保本都紧）
        # r3.11 浮盈保护：按这笔仓到过的最高浮盈（现价 + 开仓以后的 1 分钟收盘价，不用插针的最高 / 最低价）挪止损
        r0 = _f(rec.get("risk0"))
        if not r0 and not rec.get("breakeven") and _f(rec.get("sl")):
            r0 = abs(entry - _f(rec.get("sl")))   # 原始止损距离（还没挪过止损时的结构止损）
        if not r0 and rec.get("breakeven"):   # 审查修正：已保本 / 锁利的老记录从还留着的下单计划里补
            e_rec = _f(rec.get("entry")) or entry
            for pv in (state.get("plans") or {}).values():
                pe, ps = _f((pv or {}).get("entry")), _f((pv or {}).get("sl"))
                if pv.get("instId") == inst_id and pv.get("posSide") == side and pe and ps and abs(pe - e_rec) <= 0.005 * e_rec:
                    r0 = abs(pe - ps)
                    break
        if r0 and not _f(rec.get("risk0")):
            rec["risk0"] = round(r0, 12)
            saved[key] = rec
            changed = True
        if r0 and not rec.get("ctime") and p.get("cTime"):
            rec["ctime"] = p.get("cTime")   # 审查修正：记下开仓时间，同价位很快再开的新仓不会套用这条记录的最高点
        gain = 0.0
        if r0:
            since = max(_f(p.get("cTime")) or 0, _f(rec.get("peak_ts")) or 0)
            seen = [live] + _recent_1m_closes(inst_id, since)
            if not _f(rec.get("peak")) and _f(p.get("cTime")):
                seen += _closes_since(inst_id, _f(p.get("cTime")), "5m", 100)   # 第一次看到：补开仓以来的最高点
            peak0 = _f(rec.get("peak")) or entry
            peak = max([peak0] + seen) if long else min([peak0] + seen)
            if peak != _f(rec.get("peak")):
                rec["peak"] = peak
                saved[key] = rec
                changed = True
            rec["peak_ts"] = round(time.time() * 1000)
            gain = ((peak - entry) if long else (entry - peak)) / r0
            trails = []
            from brooks_rules import macro_trend_3r_profile_enabled
            macro_3r = macro_trend_3r_profile_enabled()
            if not macro_3r and gain >= PROFIT_LOCK_R:
                lk = entry + PROFIT_LOCK_FRAC * (peak - entry)
                lk = max(lk, be) if long else min(lk, be)
                lk = round_to_tick(lk, tick_sz, up=not long) if tick_sz else round(lk, 10)
                trails.append((lk, "浮盈锁利"))
            if not macro_3r and gain >= PROFIT_BE_R and not rec.get("breakeven"):
                trails.append((be, "浮盈保本"))   # 审查修正：锁一半那个价已经被跌穿时，退一步到保本
            ra = _f(rec.get("runner_atr"))
            if rec.get("runner") and done >= 2 and ra:   # r3.18：强趋势末段（TP2 已成交、末段 1/3 无固定 TP3）按峰值回撤 RUNNER_TRAIL_ATR 个 ATR 跟踪
                rt = (peak - RUNNER_TRAIL_ATR * ra) if long else (peak + RUNNER_TRAIL_ATR * ra)
                rt = round_to_tick(rt, tick_sz, up=not long) if tick_sz else round(rt, 10)
                trails.append((rt, "末段跟踪"))
            cur = _f(rec.get("sl")) if rec.get("breakeven") else None
            for trail in trails:
                if cur is None or ((trail[0] - cur) if long else (cur - trail[0])) >= PROFIT_STEP_R * r0 - 1e-12:
                    cands.append(trail)
        if not cands:
            continue
        ok_c = [(t, w) for t, w in cands if ((t < live * 0.9995) if long else (t > live * 1.0005))]
        if not ok_c:
            log(f"[{inst_id}] {cands[0][1]}移动跳过：现价 {live} 已在 {cands[0][0]} {'下' if long else '上'}方，"
                "止损不动（下轮价格回来再移）。")
            continue
        target, what = max(ok_c) if long else min(ok_c)   # r3.11：几个候选里取最紧的（只紧不松）
        cur_sl = _f(rec.get("sl")) if rec.get("breakeven") else None
        if cur_sl is not None and ((target <= cur_sl) if long else (target >= cur_sl)):
            continue   # 不比现在的止损紧：不动
        algos_now = active_algos(inst_id)
        if algos_now is None:
            continue  # 查不到算法单，不知道止损单在哪，不动
        sls = _sl_sorted(_our_sls(algos_now, inst_id, side), side)
        if not sls:
            continue
        tol = max(abs(target) * 1e-6, 1e-9)
        # r3.11 审查修正：已经有一张盖满整笔仓、比目标还紧的系统止损（比如上一轮撤其余段没撤干净、记录里的 sl 没更新），
        # 就不动——否则会把最远那张挪到较松的目标、再把这张更紧的当“其余段”撤掉，反而放松
        t_px, t_sz = _f(sls[0].get("slTriggerPx")), _f(sls[0].get("sz")) or 0
        if t_px is not None and t_sz >= p["pos"] - 1e-9 and abs(t_px - target) > tol \
                and ((t_px > target) if long else (t_px < target)):
            continue
        at = [a for a in sls if abs((_f(a.get("slTriggerPx")) or 0) - target) <= tol]
        a = at[0] if at else sls[-1]          # 已经移过去的那张，或者离入场价最远的那张（结构止损）
        extra = [x for x in sls if x is not a and not (   # 比目标还紧的不撤（审查修正）
            (_f(x.get("slTriggerPx")) or 0) - target > tol if long else target - (_f(x.get("slTriggerPx")) or 0) > tol)]
        if not at:
            ok, out = _okx("swap", "algo", "amend", "--instId", inst_id,
                           "--algoId", str(a.get("algoId")),
                           "--newSlTriggerPx", str(target), "--newSlOrdPx=-1")
            if not ok:
                log(f"[{inst_id}] {what}移动失败 {a.get('algoId')}：{out[-200:]}")
                continue
            log(f"[{inst_id}] {what}移动：{side} 仓"
                + (f"最高浮盈到过止损距离的 {gain:.2f} 倍" if what.startswith("浮盈") else f" TP{done} 已成交")
                + f"，止损 {a.get('slTriggerPx')} -> {target}")
        if abs((_f(a.get("sz")) or 0) - p["pos"]) > 1e-9:
            ok, out = _okx("swap", "algo", "amend", "--instId", inst_id,
                           "--algoId", str(a.get("algoId")), "--newSz", str(p["pos"]))
            if not ok:
                log(f"[{inst_id}] {what}后止损张数改成 {p['pos']} 失败：{out[-200:]}（其余止损段先留着，下轮再试）")
                continue
        all_gone = True
        for x in extra:
            ok_x, out_x = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(x.get("algoId")))
            all_gone = all_gone and ok_x
            log(f"[{inst_id}] {what}后撤掉其余止损段 {x.get('algoId')} @ {x.get('slTriggerPx')}"
                + ("" if ok_x else f"：失败 {out_x[-120:]}"))
        if not all_gone:
            # P1-1（r3.24 审计）：其余（更松）止损段没撤干净，不再 continue 跳过记录——目标段已 amend 成保本价 + 全仓，
            # 这笔已在保本，必须记下 breakeven；下一轮由 reconcile_algos 的"撤掉比记录止损更松的残留段"收尾（原来不记会被
            # _resize_sl_legs 把持仓重分回旧亏损段、保本被放松）。
            log(f"[{inst_id}] {what}：其余止损段没撤干净，已记保本，下一轮由对账撤掉更松的残留段。")
        rec["sl"] = target
        rec["stages"] = []
        rec["breakeven"] = True
        if what == "锁利":
            rec["locked"] = True
        if what == "突破保护":
            rec["runner_stopped"] = True
        if not rec.get("ctime") and p.get("cTime"):
            rec["ctime"] = p.get("cTime")
        saved[key] = rec
        changed = True
    if changed:
        state["positions"] = saved
        save_state(state)


move_sl_to_breakeven = protect_profits   # 旧名字（r3.2 前叫保本移动），周期和测试照常可用


def close_stale_positions(inst_id: str, log):
    """时间止损（平仓设计 3）：持仓超过 8 小时还没碰到 TP1（张数还是满仓），市价平掉。
    TP1 已成交过的（张数减半、已保本）不管，让它自己走到 TP2/止损；r3.11 起浮盈保护已把止损挪到保本以上的也不管（已保本）。
    开仓时间只取持仓 cTime，拿不到就跳过本轮（不猜——2026-11-28 复查 L4：
    state 的 updated_at 是记录最后更新时间，晚于开仓，会低估仓龄）。"""
    from brooks_rules import macro_trend_3r_profile_enabled
    if macro_trend_3r_profile_enabled():
        return   # macro_trend_3r：4H/1H 顺势 3R 持仓自然跨天，不做 8 小时强制截断
    state = load_state()
    saved = state.get("positions") or {}
    now_ms = time.time() * 1000
    positions = open_positions(inst_id)
    if positions is None:
        log(f"[{inst_id}] 查持仓失败，跳过本轮时间止损。")
        return
    for p in positions:
        side = p["posSide"]
        key = f"{inst_id}|{side}"
        if position_owner(inst_id, p) != "system":
            continue   # r3.0：手动仓不管（不做时间止损）
        # state 记录属于上一笔单时不可信（r3.2 审查修正：按开仓时间认，旧仓保本后的记录不能让新仓逃过时间止损）
        rec = _rec_for(saved.get(key), p)
        # TP1 已成交（已保本或正在移）的不管，让它自己走到后面几段止盈 / 止损。r3.2 起止损也分段：被止损段平掉
        # 一部分、还没碰过 TP1 的照样按时间止损（不能再按“张数少了”判断 TP1 成交）
        if rec.get("breakeven") or int(rec.get("tp_done") or 0) >= 1:
            continue
        orig_sz = _f(rec.get("sz")) or 0
        if orig_sz and p["pos"] < orig_sz * 0.75 and not (rec.get("stages") or rec.get("tp3")):
            continue  # r3.2 之前的仓（两段止盈、一张止损）：张数少了一半就是 TP1 成交了
        c_time = _f(p.get("cTime"))
        if not c_time:
            continue  # 拿不到开仓时间就不猜，跳过本轮（2026-11-28 复查 L4）
        age_h = (now_ms - c_time) / 3600000
        if age_h <= TIME_STOP_HOURS:
            continue
        log(f"[{inst_id}] 时间止损：{side} 仓已持 {age_h:.1f} 小时未碰 TP1，市价平掉。")
        if close_position_market(inst_id, side, log):
            saved.pop(key, None)
            state["positions"] = saved
            save_state(state)


_LAST_MANUAL_PNL = [0.0]
_LAST_SYSTEM_PNL = [None, 0.0]   # r3.10：最近一次查到的今天系统单已实现盈亏和查询时间（周期的“每天上限”复用，不再查一次）


def _closed_owner(row: dict, state: dict) -> str:
    """一笔已平仓位是谁开的（r3.2.2 熔断只算系统的单）：系统仓日志 / owned 按开仓时间对上 → system；
    开仓成交带 tag=CLI → system；开仓成交都是别的 tag（用户在 App 里下的）或记成混合仓 → manual；
    r3.4.2（用户 2026-11-30 提醒“成交记录只拉 100 条，手动单被算成系统”）：成交记录里找不到（CLI 只拉得到每个标的最近
    100 条，手动单多时开仓成交会被挤出去）→ 再看系统的保护记录（开仓时间）和下单计划（入场价），都对不上按 manual。
    系统自己的开仓路径（触发单、区间单、市价补单）都会写系统仓日志，所以系统的仓不会因此漏算。"""
    inst, side, c = row.get("instId"), row.get("posSide"), _f(row.get("cTime"))
    key = f"{inst}|{side}"
    mix = (state.get("mixed") or {}).get(key) or {}
    if c and _f(mix.get("cTime")) and abs(_f(mix.get("cTime")) - c) <= 5000:
        return "manual"
    cands = [x for x in (state.get("owned_log") or []) if isinstance(x, dict)] + [(state.get("owned") or {}).get(key) or {}]
    for x in cands:
        if c and _f(x.get("cTime")) and abs(_f(x.get("cTime")) - c) <= 5000 and                 (x.get("inst", inst) == inst and x.get("side", side) == side):
            return "system"
    fills = _recent_fills(inst)
    truncated = bool(fills) and len(fills) >= 100   # P0-2：CLI fills 每标的最多 100 条，到顶说明开仓成交可能被挤出去（不可靠）
    if fills:
        open_side = "buy" if side == "long" else "sell"
        u = _f(row.get("uTime")) or float("inf")
        opening = [f for f in fills if isinstance(f, dict) and f.get("posSide") == side and f.get("side") == open_side
                   and c and c - 2000 <= (_f(f.get("ts")) or 0) <= u]
        if any(f.get("tag") == SYSTEM_TAG for f in opening):
            return "system"
        if opening and all(isinstance(f.get("tag"), str) for f in opening):
            return "manual"
    prot = (state.get("positions") or {}).get(key) or {}
    if c and _f(prot.get("ctime")) and abs(_f(prot.get("ctime")) - c) <= 5000:
        return "system"   # 系统的保护记录（防护按系统仓管过这笔）——按开仓时间精确对上，可靠
    # P0-2（r3.24 审计）：价格邻近残留计划的回退不看杠杆，会把手动 50x SOXL 的爆仓误判成系统单（污染熔断 / 动态额度）。
    # 成交记录被 100 条上限截断时（手动单多、开仓成交被挤出），这个回退最不可信 → 保守判 manual，不让手动仓污染系统风控。
    op = _f(row.get("openAvgPx"))
    if not truncated:
        for pv in (state.get("plans") or {}).values():
            e = _f((pv or {}).get("entry")) if isinstance(pv, dict) else None
            if isinstance(pv, dict) and pv.get("instId") == inst and pv.get("posSide") == side and e and op \
                    and abs(e - op) / op <= 0.005:
                return "system"   # 对得上系统的下单计划（成交记录没截断时才信）
    return "manual"   # 都对不上 / 成交记录已截断：按手动单算（不把用户的盈亏算进熔断与动态额度）


# ── 手动仓兜底止损（r3.3，用户 2026-11-30“我自己操作会存在保护来不及挂的情况”“多空双爆”，选“只防爆仓”）──────────
# 用户自己开的仓完全没有止损时，系统挂一张兜底止损：开仓价到强平价 MANUAL_LIQ_GUARD_FRAC 处（只在快爆仓时出手，不干预
# 正常的来回）。SOXL 首次可计算时锁住总价差风险，后续只收紧。系统不改单用户止损。其他合约仍跟随强平价（加了保证金、
# 改了杠杆时强平价会变）。周期 5 分钟一轮、ops/manual_guard.py 每分钟一轮——下单时在 App 里勾选止盈止损才是第一道保护。
MANUAL_LIQ_GUARD_FRAC = 0.75
# r3.4 浮盈保护（用户 2026-11-30“同时保护浮盈”）：价格往有利方向走了 MANUAL_BE_GAIN，系统止损挪到保本（+0.1% 手续费）；
# 走到 MANUAL_LOCK_GAIN 以后锁住 MANUAL_LOCK_FRAC 的浮盈，跟着最有利价格挪，只上不下。用户自己的止损更紧时系统不挂。
MANUAL_BE_GAIN = 0.01
MANUAL_LOCK_GAIN = 0.02
MANUAL_LOCK_FRAC = 0.5
MANUAL_BE_FEE = 0.001
# r3.11（用户 2026-11-30“现在是否盈利最大化，之前MSTR利润回吐了”“不但要看亏损可控，收益也要可观才行”）：手动仓的浮盈保护门槛按
# 杠杆算——价格涨到保证金的 MANUAL_BE_ROI / 杠杆 就保本，MANUAL_LOCK_ROI / 杠杆 就锁一半（不超过上面的 1% / 2%）；50 倍时约 0.4% / 0.8%
MANUAL_BE_ROI = 0.2
MANUAL_LOCK_ROI = 0.4
# r3.11 系统单浮盈保护：按这笔仓到过的最高浮盈（现价 + 1 分钟收盘价）挪止损，只紧不松。到过止损距离的 PROFIT_BE_R 倍 → 保本价
# 加手续费；到过 PROFIT_LOCK_R 倍以上 → 至少锁住最高浮盈的 PROFIT_LOCK_FRAC；新止损比现在的紧 PROFIT_STEP_R 倍以上才改单
PROFIT_BE_R = 1.0   # r3.16（用户 2026-12-01“放开跑”）：0.7→1.0，少被 15m 噪音在刚够保本处扫出后踏空
PROFIT_LOCK_R = 1.5   # r3.16：1.0→1.5，和 TP1=2R 协调，让利润多走一程再锁
PROFIT_LOCK_FRAC = 0.5
PROFIT_STEP_R = 0.1
PROFIT_BE_FEE = 0.001   # 保本价加上往返手续费（r3.11 起 TP1 成交后的保本也加）
RUNNER_TRAIL_ATR = 1.5  # r3.18（用户 2026-12-01“放开跑”）：强趋势单末段 1/3（TP2 已成交、brooks_rules 标 runner）按峰值回撤这么多个 ATR 跟踪止盈


def _manual_lock_px(side: str, avg, peak, tick_sz=None, lever=None):
    """浮盈保护价：最有利价格的浮盈 >= 2% 时锁一半，>= 1% 时保本（+0.1%），否则 None。
    r3.11：杠杆高时门槛按保证金算——涨到保证金的 20% / 40% 就保本 / 锁一半（50 倍约 0.4% / 0.8%），不超过 1% / 2%。"""
    if not avg or not peak:
        return None
    long = side == "long"
    gain = ((peak - avg) if long else (avg - peak)) / avg
    be_gain, lock_gain = MANUAL_BE_GAIN, MANUAL_LOCK_GAIN
    lv = _f(lever)
    if lv and lv > 0:
        be_gain, lock_gain = min(be_gain, MANUAL_BE_ROI / lv), min(lock_gain, MANUAL_LOCK_ROI / lv)
    if gain >= lock_gain:
        px = avg + MANUAL_LOCK_FRAC * (peak - avg)
    elif gain >= be_gain:
        px = avg * (1 + MANUAL_BE_FEE) if long else avg * (1 - MANUAL_BE_FEE)
    else:
        return None
    if tick_sz:
        from brooks_rules import round_to_tick
        px = round_to_tick(px, tick_sz, up=not long)   # 往离现价远一点的方向取整（不至于一挂就触发）
    return px


def _manual_guard_px(side: str, avg, liq, live, tick_sz=None):
    """兜底止损价：开仓价到强平价的 75% 处；现价已经越过它时退到现价和强平价中间；还越过就返回 None。"""
    if not avg or not liq or liq <= 0:
        return None
    long = side == "long"
    if (long and liq >= avg) or (not long and liq <= avg):
        return None
    px = avg - MANUAL_LIQ_GUARD_FRAC * (avg - liq)
    if live and ((px >= live) if long else (px <= live)):
        px = liq + 0.5 * (live - liq)
    if tick_sz:
        from brooks_rules import round_to_tick
        px = round_to_tick(px, tick_sz, up=long)   # 往离强平价远的方向取整
    if live and ((px >= live) if long else (px <= live)):
        return None
    if (px <= liq) if long else (px >= liq):
        return None
    return px


def _closes_since(inst_id: str, since_ms: float, bar: str = "5m", limit: int = 100) -> list:
    """开仓以后收盘的 K 线收盘价（r3.11 审查修正：第一次看到这笔仓时——上线前就开着的单、监控中断过——用 5 分钟线补出
    开仓以来的最高点；2026-11-30 MSTR 13:05 到过 83.28，只看最近 10 根 1 分钟线会漏掉）。查不到返回空列表。"""
    span = {"1m": 60000, "5m": 300000, "15m": 900000}.get(bar, 60000)
    data = _okx_json("market", "candles", inst_id, "--bar", bar, "--limit", str(limit))
    rows = data if isinstance(data, list) else ((data.get("data") if isinstance(data, dict) else None) or [])
    out = []
    for r in rows:
        try:
            ts, close = float(r[0]), float(r[4])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if ts + span >= since_ms and close > 0:
            out.append(close)
    return out


def _recent_1m_closes(inst_id: str, since_ms: float) -> list:
    """最近 10 根 1 分钟 K 线里、开仓以后收盘的那些的收盘价（r3.4.1，用户 2026-11-30“分钟线你拿不到吗”“按你建议的来”）。
    用收盘价不用最高 / 最低价：不被插针带着把浮盈保护挪得太紧。查不到返回空列表（只用现价）。"""
    data = _okx_json("market", "candles", inst_id, "--bar", "1m", "--limit", "10")
    rows = data if isinstance(data, list) else ((data.get("data") if isinstance(data, dict) else None) or [])
    out = []
    for r in rows:
        try:
            ts, close = float(r[0]), float(r[4])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if ts + 60000 >= since_ms and close > 0:
            out.append(close)
    return out


def _manual_positive(v):
    x = _f(v)
    return x if x is not None and math.isfinite(x) and x > 0 else None


def _manual_configured_cap(log, ct_val):
    key = "PA_SOXL_MANUAL_MAX_RISK_USDT"
    raw = os.environ.get(key)
    if raw is None:
        return None
    if not _manual_positive(raw) or not _manual_positive(ct_val):
        log(f"[{_SOXL}] ALERT {key} 或合约面值无效，未应用 USDT 上限，沿用原有保护预算。")
        return None
    # Convert positive USDT amount to the persisted price-gap × contracts unit.
    return Decimal(raw) / Decimal(str(ct_val))


def _manual_risk_target(side, avg, pos, prices, saved_budget=None, tick_sz=None, *, cap=None):
    """Return requested trigger and non-increasing price-gap × contracts budget.

    The constant contract multiplier cancels for the same linear instrument.
    This bounds gross open exposure at the trigger, excluding execution costs,
    gaps and P&L previously realized on partial closes.
    """
    if side not in ("long", "short") or not _manual_positive(avg) or not _manual_positive(pos):
        raise ValueError("持仓方向、均价或张数无效")
    sign = 1 if side == "long" else -1
    price, size = Decimal(str(avg)), Decimal(str(pos))
    levels = [Decimal(str(px)) for px in prices if _manual_positive(px)]
    budget = None
    if saved_budget is not None:
        v = _f(saved_budget)
        if v is None or not math.isfinite(v) or v < 0:
            raise ValueError("持久化风险预算无效")
        budget = Decimal(str(saved_budget))
        if cap is not None:
            budget = min(budget, cap)
    limit = budget if budget is not None else cap
    if limit is not None:
        # Without a saved budget, round the tightest of the original stop
        # and the cap, then persist its actual planned risk below.
        levels.append(price - sign * limit / size)
    if not levels:
        return None, None
    target = (max if sign == 1 else min)(levels)
    if tick_sz is not None:
        if not _manual_positive(tick_sz):
            raise ValueError("最小报价单位无效")
        tick = Decimal(str(tick_sz))
        rounding = ROUND_CEILING if sign == 1 else ROUND_FLOOR
        target = (target / tick).to_integral_value(rounding=rounding) * tick
    if target <= 0:
        raise ValueError("风险预算没有对应的正数保护价")
    if budget is None:
        budget = max(Decimal(0), sign * (price - target) * size)
    return float(target), str(budget)


def _manual_full_cover_px(users, side, pos):
    """Weakest trigger needed to cover the full position, tighter stops first."""
    levels = []
    for a in users:
        px, sz = _manual_positive(a.get("slTriggerPx")), _manual_positive(a.get("sz"))
        if str(a.get("closeFraction")) == "1":
            sz = pos
        if px and sz:
            levels.append((px, Decimal(str(sz))))
    remaining = Decimal(str(pos))
    for px, sz in sorted(levels, reverse=side == "long"):
        remaining -= sz
        if remaining <= 0:
            return px
    return None



_SOXL = "SOXL-USDT-SWAP"


def _manual_state():
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(state, dict) or not isinstance(state.get("manual_guard", {}), dict):
        raise ValueError("invalid manual protection state")
    return state


def manual_protection_pending(inst_id):
    if inst_id != _SOXL:
        return False
    try:
        return any(rec.get("confirmed") is not True for key, rec in
                   _manual_state().get("manual_guard", {}).items() if key.startswith(inst_id + "|"))
    except Exception:
        return True


def _manual_alert(side, why, log):
    log(f"[{_SOXL}] ALERT 手动{side}仓止损未确认（{why}），请在交易所核对，保留现有单。")
    return False


def _manual_stop(a, side, mode):
    return (a.get("instId") == _SOXL and a.get("posSide") == side
            and mode in ("isolated", "cross") and a.get("tdMode") == mode
            and a.get("side") == ("sell" if side == "long" else "buy")
            and a.get("ordType") in ("conditional", "oco") and a.get("state") == "live"
            and a.get("algoId") and (_manual_positive(a.get("sz")) or str(a.get("closeFraction")) == "1")
            and _manual_positive(a.get("slTriggerPx")) and _f(a.get("slOrdPx")) == -1
            and a.get("slTriggerPxType") == "last")


def _manual_terminal(side, rec, flat=False):
    # Active-list absence is not proof. Use the same-account read-only detail
    # lookup, including the client ID if the original acknowledgement was lost.
    aid, cid = rec.get("algoId"), rec.get("manual_client_id")
    if not (aid or cid):
        return False
    try:
        from auto_trade_cycle import _trigger_algo_detail
        rows = _ok_rows(_trigger_algo_detail(aid) if aid else _trigger_algo_detail(client_id=cid))
        if not rows or len(rows) != 1:
            return False
        r = rows[0]
        return (r.get("instId") == _SOXL and r.get("posSide") == side and r.get("ordType") == "conditional"
                and r.get("side") == ("sell" if side == "long" else "buy")
                and r.get("algoId") and (not aid or str(r["algoId"]) == str(aid))
                and (not cid or r.get("algoClOrdId") == cid)
                and (r.get("state") in ("canceled", "order_failed") or (flat and r.get("state") == "effective")))
    except Exception:
        return False


def _forget_manual_order(rec):
    for field in ("algoId", "manual_client_id", "kind", "px", "confirmed_qty"):
        rec.pop(field, None)


def _manual_owned(rows, side, rec, mode):
    aid, cid = rec.get("algoId"), rec.get("manual_client_id")
    found = [a for a in rows if (aid and str(a.get("algoId")) == str(aid))
             or (cid and a.get("algoClOrdId") == cid)]
    if not found:
        return []
    a = found[0]
    if (len(found) != 1 or not _manual_stop(a, side, mode) or a.get("ordType") != "conditional"
            or not _manual_positive(a.get("sz"))
            or (aid and str(a.get("algoId")) != str(aid)) or (cid and a.get("algoClOrdId") != cid)
            or (not cid and a.get("tag") != SYSTEM_TAG)):
        raise ValueError("不匹配的保护单")
    return found


def _manual_same_position(p):
    rows = open_positions(_SOXL)
    matches = [q for q in rows or [] if q["posSide"] == p["posSide"]]
    return len(matches) == 1 and all(p.get(k) == matches[0].get(k) for k in ("cTime", "avgPx", "pos", "mgnMode"))


def _sync_manual_stop(state, rec, p, mine, target, kind, covered, log):
    from pa_agent_bridge_live_soxl import build_sl_algo_cmd
    import uuid
    side, pos = p["posSide"], p["pos"]
    rec["confirmed"] = False
    price = rec["floor_px"]
    sign = 1 if side == "long" else -1

    def user_cover(rows, own):
        users = [a for a in rows if a not in own and not is_system_order(a) and _manual_stop(a, side, p["mgnMode"])]
        if len(set(str(a["algoId"]) for a in users)) != len(users):
            return False
        px = _manual_full_cover_px(users, side, pos)
        return px is not None and sign * (px-price) >= 0

    def matches(a):
        return _f(a["sz"]) == pos and sign * (_f(a["slTriggerPx"])-price) >= 0

    if not _manual_same_position(p):
        return _manual_alert(side, "持仓变动", log)
    if covered and mine:
        rows = active_algos(_SOXL)
        if rows is None or not _manual_owned(rows, side, rec, p["mgnMode"]) or not user_cover(rows, mine):
            return _manual_alert(side, "用户覆盖变动", log)
        save_state(state)
        _okx("swap","algo","cancel","--instId",_SOXL,"--algoId",str(mine[0]["algoId"]))
    elif not covered and mine:
        a = mine[0]
        if not matches(a):
            rows = active_algos(_SOXL)
            fresh = _manual_owned(rows or [], side, rec, p["mgnMode"])
            if not fresh or any(fresh[0].get(k) != a.get(k) for k in ("sz", "slTriggerPx")):
                return _manual_alert(side, "保护单已变动", log)
            args=["swap","algo","amend","--instId",_SOXL,"--algoId",str(a["algoId"])]
            if _f(a["sz"]) != pos:
                args += ["--newSz",str(pos)]
            if sign * (_f(a["slTriggerPx"])-price)<0:
                args += ["--newSlTriggerPx",str(price),"--newSlOrdPx=-1"]
            save_state(state)
            _okx(*args)
    elif not covered:
        cid = "mg" + uuid.uuid4().hex[:30]
        rec["manual_client_id"] = cid
        save_state(state)  # fence before send, including a crash or a missing reply
        cmd = build_sl_algo_cmd(_SOXL,side,target,pos,td_mode=p["mgnMode"])
        # Agent Trade Kit 1.5.2 maps this CLI option to REST algoClOrdId.
        reply = _okx_json(*cmd[3:], "--cxlOnClosePos", "--clOrdId", cid)
        reply_rows = reply.get("data") if isinstance(reply,dict) else reply
        if isinstance(reply_rows,list) and len(reply_rows)==1:
            r=reply_rows[0]
            if r.get("algoClOrdId")==cid and not r.get("algoId") and str(r.get("sCode")) in ("51000","51008","51020","51121"):
                _forget_manual_order(rec)
                return _manual_alert(side,"提交明确拒绝",log)
    after = active_algos(_SOXL)
    if after is None or not _manual_same_position(p):
        return _manual_alert(side,"交易所回读失败或持仓变动",log)
    owned = _manual_owned(after, side, rec, p["mgnMode"])
    if covered:
        if owned or not user_cover(after,owned):
            return _manual_alert(side,"用户接管未确认",log)
        _forget_manual_order(rec)
        rec["confirmed"]=True
        return True
    if not owned or not matches(owned[0]):
        return _manual_alert(side,"目标价或数量未生效",log)
    a=owned[0]
    rec.update(confirmed=True, confirmed_qty=pos, algoId=str(a["algoId"]),px=_f(a["slTriggerPx"]),kind=kind)
    if not mine or not matches(mine[0]):
        log(f"[{_SOXL}] 手动{side}仓已核实{kind}止损 {rec['px']}，数量 {pos}。")
    return True


def protect_manual_positions(inst_id: str, log, tick_sz: float | None = None, ct_val=1.0):
    """手动仓仅管理系统自己的止损。SOXL 按建仓时间区分生命周期，预算和请求保护价持久化。

    预算覆盖当前仓位的计划价差风险。目标不可挂时保留现有单，报警，不主动平仓。
    """
    from pa_agent_bridge_live_soxl import run_cmd, build_sl_algo_cmd
    strict = inst_id == _SOXL
    positions = open_positions(inst_id)
    if positions is None:
        return _manual_alert("", "持仓查询失败", log) if strict else None
    algos = active_algos(inst_id)
    if algos is None:
        return _manual_alert("", "保护单查询失败", log) if strict else None
    state = _manual_state() if strict else load_state()
    guard = state.setdefault("manual_guard", {})
    ok_all = True
    changed = False
    held = set()
    now_ms = time.time() * 1000
    for p in positions:
        side = p["posSide"]
        key = f"{inst_id}|{side}"
        held.add(side)
        owner = position_owner(inst_id,p)
        if owner != "manual":
            if strict and owner != "system":
                ok_all = _manual_alert(side, "持仓归属不明", log)
            continue   # 系统仓由前面的防护管；认不出的这一轮不动
        long = side == "long"
        avg, pos = p["avgPx"], p["pos"]
        sls = [a for a in algos if a.get("posSide") == side and _f(a.get("slTriggerPx"))]
        rec = dict(guard.get(key) or {})
        mine = [a for a in sls if rec.get("algoId") and str(a.get("algoId")) == str(rec.get("algoId"))]
        users = [a for a in sls if not is_system_order(a)]
        if strict:
            rec["confirmed"] = False
            guard[key] = rec
            changed = True
            try:
                mine = _manual_owned(algos, side, rec, p["mgnMode"])
            except ValueError:
                _manual_alert(side, "委托身份不匹配", log)
                continue
            if not mine and (rec.get("manual_client_id") or rec.get("algoId")):
                if not _manual_terminal(side, rec):
                    _manual_alert(side, "上次委托状态未知，暂不重复提交", log)
                    continue
                _forget_manual_order(rec)
            if mine:
                rec["algoId"] = str(mine[0]["algoId"])
            if p.get("mgnMode") not in ("isolated", "cross"):
                _manual_alert(side, "保证金模式未知", log)
                continue
            if not _manual_positive(p.get("cTime")):
                _manual_alert(side, "缺建仓时间", log)
                continue
            users = [a for a in users if _manual_stop(a, side, p["mgnMode"]) and a not in mine]
            if len(set(str(a["algoId"]) for a in users)) != len(users):
                _manual_alert(side, "保护单重复", log)
                continue
        if any(is_system_order(a) and a not in mine for a in sls):
            if strict:
                _manual_alert(side, "其他系统保护委托尚未核实", log)
            continue   # 还有别的系统止损（比如混了手动单之前系统挂的那张）：由那张保护，不再加
        if strict:
            if not _manual_positive(avg) or not _manual_positive(pos) or side not in ("long", "short"):
                rec.update(confirmed=False, error="invalid_position")
                guard[key] = rec
                changed = True
                log(f"[{inst_id}] ALERT 手动仓持仓数据无效，保留原保护，请核对。")
                continue
            ctime, old_ctime = _manual_positive(p.get("cTime")), _manual_positive(rec.get("cTime"))
            if ctime and old_ctime and ctime != old_ctime:
                rec = {k:rec[k] for k in ("algoId", "manual_client_id") if k in rec} if mine else {}
            old_avg, old_qty = _manual_positive(rec.get("avg")), _manual_positive(rec.get("qty"))
            if (old_avg and avg != old_avg) or (old_qty and pos > old_qty):
                rec.update(peak=avg, since=now_ms)  # never reuse a pre-add peak on the new basis
        else:
            new_pos = bool(_f(rec.get("cTime")) and _f(p.get("cTime"))
                           and abs(_f(rec.get("cTime")) - _f(p.get("cTime"))) > 5000)
            added = bool(avg and _f(rec.get("avg")) and abs(_f(rec.get("avg")) - avg) / avg > 0.001)
            if new_pos or added:   # 新仓 / 加仓：最有利价格和止损类型重算；系统那张还在就留着按新仓改
                rec = {"algoId": rec.get("algoId"), "since": now_ms} if mine else {"since": now_ms}
        live = live_price(inst_id)
        if strict:
            live = _manual_positive(live)
        peak = (_manual_positive(rec.get("peak")) if strict else _f(rec.get("peak"))) or avg
        if avg:   # r3.4.1：加上开仓（或加仓）以后的 1 分钟 K 线收盘价
            since = max(_f(p.get("cTime")) or 0, _f(rec.get("since")) or 0)
            seen = ([live] if live else []) + _recent_1m_closes(inst_id, since)
            if seen:
                peak = max([peak] + seen) if long else min([peak] + seen)
        cur = _f(mine[0].get("slTriggerPx")) if mine else None
        tighter = (lambda x, y: x >= y) if long else (lambda x, y: x <= y)   # x 和 y 一样紧或更紧
        lock = _manual_lock_px(side, avg, peak, tick_sz, p.get("lever")) if avg else None
        if strict:
            user_px = _manual_full_cover_px(users, side, pos)
            if lock is not None and (not live or tighter(lock, live)):
                lock = None
            bs = _manual_guard_px(side, avg, _manual_positive(p.get("liqPx")), live, tick_sz)
            budget = rec.get("risk_budget_px_qty")
            try:
                if "floor_px" in rec and (not _manual_positive(rec["floor_px"]) or budget is None):
                    raise ValueError("持久化保护价或预算缺失")
                if budget is None and mine and old_avg and _manual_positive(cur):
                    # Existing installations have no budget. Recover the prior
                    # size from the recorded system stop when available.
                    prior_size = old_qty or _manual_positive(mine[0].get("sz"))
                    if prior_size:
                        _, budget = _manual_risk_target(side, old_avg, prior_size, [cur])
                target, budget = _manual_risk_target(
                    side, avg, pos, [bs, lock, cur, rec.get("floor_px"), rec.get("px"), user_px],
                    budget, tick_sz, cap=_manual_configured_cap(log, ct_val),
                )
            except ValueError as exc:
                rec.update(confirmed=False, error="invalid_risk_state")
                guard[key] = rec
                changed = True
                log(f"[{inst_id}] ALERT 手动{side}仓{exc}，保留原保护，请核对。")
                continue
            rec.update(cTime=ctime or old_ctime, peak=peak, avg=avg, qty=pos, confirmed=False)
            rec.pop("error", None)
            if target is not None:
                rec.update(floor_px=target, risk_budget_px_qty=budget)
            guard[key] = rec
            state["manual_guard"] = guard
            save_state(state)  # persist intent before any exchange mutation, px remains confirmed only
            changed = True
            liq = _manual_positive(p.get("liqPx"))
            past_liq = target is not None and liq is not None and tighter(liq, target)
            if target is None or live is None or tighter(target, live) or past_liq:
                rec["error"] = "risk_trigger_unavailable"
                log(f"[{inst_id}] ALERT 手动{side}仓无法挂满足预算的止损（目标 {target}，现价 {live}，强平 {liq}），"
                    "保留已有保护，覆盖未确认，请立即核对。")
                continue
            kind = "浮盈保护" if tighter(target, avg) else "兜底"
            covered = user_px is not None and tighter(user_px, target)
            if covered:
                target = None
            try:
                _sync_manual_stop(state, rec, p, mine, target, kind, covered, log)
            except Exception:
                rec["confirmed"] = False
                _manual_alert(side, "提交或回读异常", log)
            continue
        user_cov = sum(_f(a.get("sz")) or 0 for a in users)
        target, kind, covered = None, None, False
        if lock is not None and live and ((lock < live) if long else (lock > live)):
            target, kind = lock, "浮盈保护"
        if rec.get("kind") == "浮盈保护" and cur is not None and (target is None or tighter(cur, target)):
            target, kind = cur, "浮盈保护"      # 只上不下：已经挂着的浮盈保护不往回挪
        if target is not None:   # 浮盈保护：用户和它一样紧或更紧的止损盖满整笔仓才让
            if sum(_f(a.get("sz")) or 0 for a in users if tighter(_f(a.get("slTriggerPx")), target)) >= pos - 1e-9:
                target, covered = None, True
        elif user_cov >= pos - 1e-9:
            covered = True   # 没有浮盈保护时：用户自己的止损已经盖满整笔仓，兜底不需要
        else:
            if mine and rec.get("kind") == "兜底":
                bs = _manual_guard_px(side, avg, p.get("liqPx"), None, tick_sz)   # 只跟着强平价挪
                target = bs if bs is not None else cur                            # 算不出就留着原来那张
            else:
                target = _manual_guard_px(side, avg, p.get("liqPx"), live, tick_sz)
            kind = "兜底" if target is not None else None
        rec.update(cTime=p.get("cTime"), peak=peak, avg=avg)
        if target is None:
            if covered:
                for a in mine:
                    ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(a.get("algoId")))
                    log(f"[{inst_id}] 手动{side}仓你自己的止损已经盖满整笔仓，撤掉系统的{rec.get('kind') or '兜底'}止损 "
                        f"{a.get('slTriggerPx')}" + ("" if ok else f"：失败 {out[-120:]}"))
                    if ok:
                        rec.pop("algoId", None)
                        rec.pop("kind", None)
            elif not sls:
                log(f"[{inst_id}] 手动{side}仓没有止损，但拿不到强平价（或现价已贴着强平价），兜底止损这一轮不挂。")
            guard[key] = rec
            changed = True
            continue
        if mine:   # 跟随：浮盈保护按价格挪（只上不下），兜底按强平价变化挪；张数跟随持仓
            a = mine[0]
            step = (max((tick_sz or 0) * 0.5, abs(target) * 0.0005) if kind == "浮盈保护"
                    else 0.1 * (abs((avg or target) - (p.get("liqPx") or target)) or abs(target)))
            if cur is None or abs(cur - target) > step:
                ok, out = _okx("swap", "algo", "amend", "--instId", inst_id, "--algoId", str(a.get("algoId")),
                               "--newSlTriggerPx", str(target), "--newSlOrdPx=-1")
                log(f"[{inst_id}] 手动{side}仓{kind}：系统止损 {cur} -> {target}（均价 {avg}，最有利价格 {peak}）"
                    + ("" if ok else f"：失败 {out[-120:]}"))
                if not ok:
                    guard[key] = rec
                    changed = True
                    continue
            if abs((_f(a.get("sz")) or 0) - pos) > 1e-9:
                _okx("swap", "algo", "amend", "--instId", inst_id, "--algoId", str(a.get("algoId")),
                     "--newSz", str(pos))
            rec.update(kind=kind, px=target)
            guard[key] = rec
            changed = True
            continue
        td = p.get("mgnMode") or "isolated"
        placed = run_cmd(build_sl_algo_cmd(inst_id, side, target, pos, td_mode=td) + ["--cxlOnClosePos"]) or \
            run_cmd(build_sl_algo_cmd(inst_id, side, target, pos, td_mode=td))
        if not placed:
            log(f"[{inst_id}] 手动{side}仓{kind}止损挂单失败，下一轮再试。")
            guard[key] = rec
            changed = True
            continue
        after = active_algos(inst_id) or []
        new = [a for a in after if a.get("posSide") == side and is_system_order(a)
               and abs((_f(a.get("slTriggerPx")) or 0) - target) <= max(abs(target) * 1e-6, 1e-9)]
        if new:
            rec.update(algoId=str(new[0].get("algoId")), kind=kind, px=target, at=time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"[{inst_id}] 手动{side}仓挂上系统的{kind}止损 {target}（均价 {avg}、强平 {p.get('liqPx')}、最有利价格 {peak}；"
                "你自己的止损盖满整笔仓后系统就撤掉这张）")
        guard[key] = rec
        changed = True
    for key in [k for k in guard if k.startswith(inst_id + "|") and k.split("|", 1)[1] not in held]:
        rec = guard[key]
        if strict and (rec.get("manual_client_id") or rec.get("algoId")) and not rec.get("confirmed"):
            side = key.split("|",1)[1]
            if not _manual_terminal(side, rec, flat=True):
                _manual_alert(side, "平仓后保护委托仍待核实", log)
                continue
        guard.pop(key, None)   # 仓位没了：记录清掉（交易所上的单由对账当孤儿撤）
        changed = True
    if changed:
        state["manual_guard"] = guard
        save_state(state)

    if strict:
        return ok_all and not manual_protection_pending(inst_id)

_HIST_LIMIT = 100   # OKX positions-history 单次返回上限（全账户、按 uTime 新→旧）


def _window_truncated(rows, cutoff_ms: float) -> bool:
    """这一屏平仓记录是否不足以覆盖 [cutoff_ms, 现在]：取满 _HIST_LIMIT 条、且最旧一条仍在 cutoff 之后，
    就说明 cutoff 到现在的平仓笔数超过一屏、更早的被截断了。r3.15：候选池扩到 24 + TP 三段分批 + 区间两腿
    + 用户手动单后，繁忙日很容易超 100 条；截断时宁可按“查不到”保守处理（熔断停新仓 / 暂停该标的），
    绝不拿残缺的一屏算熔断线和连亏冷却——否则已亏很多却只看见一部分，熔断失明。"""
    if not rows or len(rows) < _HIST_LIMIT:
        return False
    return min((_f(r.get("uTime")) or 0) for r in rows) >= cutoff_ms


def daily_realized_pnl(inst_ids: list[str]) -> float | None:
    """今天（北京时间 00:00 起）系统自己开的已平仓位的已实现盈亏之和（USDT）。OKX positions-history 的 realizedPnl
    = pnl + fee + fundingFee + liqPenalty + settledPnl，即净额（手续费 / 资金费 / 强平罚金都已扣）——别再另外减一次 fee。
    r3.2.2（用户 2026-11-30“熔断只算系统的”）：用户手动开的仓不算（另记在 _LAST_MANUAL_PNL，日志里写出来）。
    查询失败返回 None（绝不可当成 0，否则熔断会在查不到记录时失明——
    2026-11-28 复查发现的同类缺陷）。"""
    cst = timezone(timedelta(hours=8))
    start = datetime.now(cst).replace(hour=0, minute=0, second=0, microsecond=0)
    start_ms = start.timestamp() * 1000
    total = manual = 0.0
    rows = _ok_rows(_okx_json("account", "positions-history",
                              "--instType", "SWAP", "--limit", str(_HIST_LIMIT)))
    if rows is None:
        return None
    if _window_truncated(rows, start_ms):   # r3.15：当日平仓笔数超过一屏，这一屏算不全，按“查不到”保守处理
        return None
    state = load_state()
    for row in rows:
        if row.get("instId") not in inst_ids:
            continue
        u_time = _f(row.get("uTime"))
        if u_time and u_time >= start_ms:
            pnl = _f(row.get("realizedPnl")) or 0
            if _closed_owner(row, state) == "manual":
                manual += pnl
            else:
                total += pnl
    _LAST_MANUAL_PNL[0] = manual
    _LAST_SYSTEM_PNL[:] = [total, time.time()]
    return total


_HIST_CACHE = {"ts": 0.0, "rows": None}   # r3.8 审查修正：全账户平仓记录，30 秒内复用（候选池加大后每轮要问很多个标的）


def _recent_history_rows(max_age_s: float = 30.0):
    now = time.time()
    if _HIST_CACHE["rows"] is not None and now - _HIST_CACHE["ts"] < max_age_s:
        return _HIST_CACHE["rows"]
    rows = _ok_rows(_okx_json("account", "positions-history", "--instType", "SWAP", "--limit", str(_HIST_LIMIT)))
    if rows is not None:
        _HIST_CACHE.update(ts=now, rows=rows)
    return rows


def recent_losing_closes(inst_id: str, hours: int = 2) -> int | None:
    """最近 hours 小时内该标的的亏损平仓次数（按平仓时间 uTime + 已实现 < 0）。
    2026-11-28 13:40 优化：5m 噪音里连续止损是绞肉机（SOXL 13:03–13:07 两连止损
    -0.64 / -0.89），2 次亏损平仓后暂停该标的开新仓，等亏损记录滑出窗口再恢复；
    防护照常跑。查询失败返回 None（绝不可当成 0，否则暂停会在查不到记录时失明）。"""
    now_ms = time.time() * 1000
    start_ms = now_ms - hours * 3600 * 1000
    n = 0
    rows = _recent_history_rows()
    if rows is None:
        return None
    if _window_truncated(rows, start_ms):   # r3.15：最近 2h 平仓笔数超过一屏，看不全，按“查不到”保守暂停该标的
        return None
    for row in rows:
        if row.get("instId") != inst_id:
            continue
        u_time = _f(row.get("uTime"))
        if u_time and u_time >= start_ms:
            if (_f(row.get("realizedPnl")) or 0) < 0:
                n += 1
    return n


# r3.2.1（用户 2026-11-30“批准 r3.2.1，取消今日熔断”）：ops/breaker_override.json 的 date 是今天（北京时间）时，熔断线到了也
# 照常开仓；只管当天，过了北京时间 0 点自动失效。查不到平仓记录时照旧本轮不开新仓（不受这个开关影响）。
BREAKER_OVERRIDE_FILE = BASE / "ops" / "breaker_override.json"


def _breaker_cancelled_today():
    """用户取消了今天的熔断限制就返回用户原话，否则 None。"""
    try:
        d = json.loads(BREAKER_OVERRIDE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    return (d.get("approved_message") or "用户取消") if isinstance(d, dict) and d.get("date") == today else None


def _effective_daily_loss_limit() -> float:
    raw = os.environ.get("PA_DAILY_LOSS_LIMIT_USDT", "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0:
                return round(val, 2)
        except ValueError:
            pass
    return float(DAILY_LOSS_LIMIT)


def breaker_status(inst_ids: list[str], log) -> str:
    """每日熔断（r3.1 起分三种）：\"tripped\" 今天已实现盈亏 <= -有效熔断线，当天不再开新仓；
    \"unknown\" 查不到平仓记录，保守处理本轮不开新仓（绝不能当成没亏过）；\"ok\" 正常。"""
    pnl = daily_realized_pnl(inst_ids)
    if pnl is None:
        log("熔断检查失败（查不到平仓记录，或当日平仓笔数超过一屏 100 条），保守处理：本轮不开新仓。")
        return "unknown"
    eff_limit = _effective_daily_loss_limit()
    log(f"今日已实现盈亏（只算系统的单）{pnl:+.2f} USDT（熔断线 -{eff_limit:.2f}，"
        f"手动单 {_LAST_MANUAL_PNL[0]:+.2f} 不算）")
    if pnl <= -eff_limit:
        why = _breaker_cancelled_today()
        if why:
            log(f"熔断线已到（今日已亏 {abs(pnl):.2f} USDT），但用户取消了今天的熔断限制（{why}），照常开仓。")
            return "ok"
        log(f"熔断触发：今日已亏 {abs(pnl):.2f} USDT，今天不再开新仓。")
        return "tripped"
    return "ok"


def breaker_tripped(inst_ids: list[str], log) -> bool:
    """兼容旧调用：查不到记录也按熔断（不开新仓）。"""
    return breaker_status(inst_ids, log) != "ok"
