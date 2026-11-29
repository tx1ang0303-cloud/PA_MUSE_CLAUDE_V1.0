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
import subprocess
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE = Path("/home/hatch/workspace/okx-demo-setup")
STATE_FILE = BASE / "trade_state.json"
DAILY_LOSS_LIMIT = 60.0  # USDT，用户 2026-11-29 01:01 定单笔加大到 100/50，熔断 -40→-60（原 2026-11-28 05:03 从 10 按比例放到 40，额度 50→200）
STALE_MINUTES = 120  # 用户 2026-11-28 11:49 全放宽：从 60 放到 120，远单多一倍时间等回踩
MAX_DEV = 0.02  # 用户 2026-11-28 11:49 全放宽：偏离上限 1% -> 2%（桥接规则 6 同步改）
TIME_STOP_HOURS = 8  # 平仓设计（用户 2026-11-28 11:23 三项全做）：持仓超 8 小时未碰 TP1，市价平掉


def _okx_json(*args, timeout=60):
    try:
        r = subprocess.run(["okx", "--profile", "live", "--json", *args],
                           capture_output=True, text=True, timeout=timeout)
        return json.loads(r.stdout)
    except Exception:
        return None


def _okx(*args, timeout=60):
    r = subprocess.run(["okx", "--profile", "live", *args],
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
        pos = _f(e.get("pos")) or 0
        if pos > 0:
            out.append({"posSide": e.get("posSide"), "pos": pos,
                        "avgPx": _f(e.get("avgPx")),
                        "margin": _f(e.get("margin")) or 0,
                        "cTime": _f(e.get("cTime"))})
    return out


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8")) \
            if STATE_FILE.exists() else {}
    except Exception:
        return {}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                          encoding="utf-8")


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
        if str(ord_id) in keep:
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
    from pa_agent_bridge_live_soxl import (run_cmd, split_tp, round_tick, place_tp_legs,
                                           tp_limit_orders, build_sl_algo_cmd)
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
    for p in positions:
        side = p["posSide"]
        if position_owner(inst_id, p) != "system":
            log(f"[{inst_id}] {side} 仓不是系统开的（手动单，或这一轮认不出），防护不管。")
            continue
        side_algos = [a for a in algos if a.get("posSide") == side]
        has_sl = any(_f(a.get("slTriggerPx")) for a in side_algos)
        has_tp = any(_f(a.get("tpTriggerPx")) for a in side_algos) \
            or bool(tp_limit_orders(orders_all, side))
        if has_sl and has_tp:
            continue
        key = f"{inst_id}|{side}"
        avg = p["avgPx"] or live_price(inst_id)
        sl = tp1 = tp2 = None
        src = None
        # 候选优先级：state 记录 > 下单时记的计划（按入场价 0.5% 紧匹配）> Tier 2b 计划。
        # 2026-11-29：删掉“最新决策”——它每 15 分钟变一次，不能用来保护已有仓位。
        plan_cand = None
        if avg:
            _matches = [pv for pv in plan_list
                        if pv.get("posSide") == side
                        and abs(_f(pv.get("entry")) - avg) / avg <= 0.005]
            if _matches:
                # 同一标的+方向可能有多条计划（先后下单），取最近一条
                _pv = _matches[-1]
                plan_cand = {"sl": _f(_pv.get("sl")), "tp1": _f(_pv.get("tp1")),
                             "tp2": _f(_pv.get("tp2")), "entry": _f(_pv.get("entry"))}
        for name, cand in (("state 记录", saved.get(key)),
                           ("下单计划", plan_cand),
                           ("Tier 2b 计划", t2b_prot.get(side))):
            if cand and _cand_ok(cand, avg):
                sl, tp1, tp2 = cand["sl"], cand["tp1"], cand.get("tp2")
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
        missing = ("止损" if not has_sl else "") + ("止盈" if not has_tp else "")
        log(f"[{inst_id}] {side} 仓 {p['pos']} 张缺{missing}腿，按{src}补挂 "
            f"SL {sl} / TP1 {tp1} / TP2 {tp2}")
        # 先补止损（条件单市价），再补止盈（r2.4：限价挂单，挂不上的腿退回条件单；place_tp_legs 自己复查）。
        # 止损失败也照样去补止盈：两条腿互不依赖，不能因为一条失败就让另一条也空着。
        ok_sl_cmd = run_cmd(build_sl_algo_cmd(inst_id, side, sl, p["pos"])) if not has_sl else True
        ok_tp_place, tp_how = (True, "")
        if not has_tp:
            ok_tp_place, tp_how = place_tp_legs(inst_id, side, split_tp(p["pos"], tp1, tp2, lot_sz),
                                                tick_sz)
            log(f"[{inst_id}] {side} 仓止盈补挂：{tp_how}")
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
        elif not ok:
            log(f"[{inst_id}] 补挂后复查：止损{'在' if ok_sl_cmd else '缺'}、"
                f"止盈{'在' if ok_tp_place else '缺'}，下轮重试。")
        if ok:
            fixed.append(side)
            saved[key] = {"instId": inst_id, "posSide": side, "sz": p["pos"],
                          "entry": p["avgPx"], "sl": sl, "tp1": tp1, "tp2": tp2,
                          "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        else:
            log(f"[{inst_id}] {side} 仓保护单补挂失败，下轮重试。")
    if fixed:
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
    rec = (st.get("orders") or {}).get(pv.get("posSide")) or (st.get("filled") or {}).get(pv.get("posSide")) or {}
    px = _f(rec.get("px")) or _f(rec.get("entry"))
    return bool(entry and px and abs(entry - px) <= max(abs(px) * 1e-6, 1e-9))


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


def mark_owned(inst_id: str, side: str, c_time, source: str):
    """记下“这笔仓是系统开的”（周期确认自己的触发单 / 区间单成交时调用），按开仓时间认仓位。"""
    state = load_state()
    owned = state.get("owned") or {}
    owned[f"{inst_id}|{side}"] = {"cTime": _f(c_time), "source": source,
                                  "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    state["owned"] = owned
    save_state(state)


def mark_mixed(inst_id: str, side: str, c_time):
    """记下“这笔仓混了手动单”（系统的区间单成交并进了用户同方向的手动仓，r3.1 复审修正）：防护按手动单处理，
    一律不碰（系统那部分有下单时附带的止损兜着）。按开仓时间认仓位。"""
    state = load_state()
    mixed = state.get("mixed") or {}
    mixed[f"{inst_id}|{side}"] = {"cTime": _f(c_time), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    state["mixed"] = mixed
    save_state(state)


def _range_unresolved(inst_id: str, side) -> bool:
    """区间系统在这个方向还挂着单、却没有认领成交（r3.1 最后确认修正）：这时这个方向的仓是谁的还没判断完
    （区间单刚成交、查不到最新成交量要等下一轮，或者是用户的手动单），防护这一轮不碰。读不到区间状态时按否。"""
    try:
        rs = json.loads((BASE / "range_state.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    st = rs.get(inst_id) if isinstance(rs, dict) else None
    if not isinstance(st, dict):
        return False
    return side in (st.get("orders") or {}) and side not in (st.get("filled") or {})


def _plan_matches(inst_id: str, side: str, avg_px) -> bool:
    """有没有系统下单时记的计划对得上这笔仓（入场价离均价 0.5% 内，同 attach_missing_oco 取计划的规则）。"""
    if not avg_px:
        return False
    for pv in (load_state().get("plans") or {}).values():
        if isinstance(pv, dict) and pv.get("instId") == inst_id and pv.get("posSide") == side:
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
    if _range_unresolved(inst_id, side):
        return "unknown"   # 区间系统在这个方向有单、还没认领成交：这一轮不碰（可能混了手动单，等区间系统先判断）
    rec = (state.get("owned") or {}).get(f"{inst_id}|{side}") or {}
    if c_time and _f(rec.get("cTime")) and abs(_f(rec.get("cTime")) - c_time) <= 5000:
        return "system"
    fills = _recent_fills(inst_id)
    if fills is None:
        return "unknown"
    if fills:
        open_side = "buy" if side == "long" else "sell"
        opening = [f for f in fills if isinstance(f, dict) and f.get("posSide") == side
                   and f.get("instId", inst_id) == inst_id
                   and f.get("side") == open_side
                   and (not c_time or (_f(f.get("ts")) or 0) >= c_time - 2000)]
        if any(f.get("tag") == SYSTEM_TAG for f in opening):
            return "system"
        if any(isinstance(f.get("tag"), str) for f in opening):
            return "manual"
    return "system" if _plan_matches(inst_id, side, _f(p.get("avgPx"))) else "manual"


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
    manual_sides = {s for s, p in positions.items() if position_owner(inst_id, p) != "system"}   # 含认不出的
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
            for o in tp_limit_orders(orders_all, side_any):
                if side_any in manual_sides or not is_system_order(o):
                    continue   # r3.0：手动仓的止盈、用户自己挂的单不碰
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
    for a in algos:
        side = a.get("posSide")
        if side in manual_sides:
            continue   # r3.0：手动仓上的保护单不碰
        if side not in positions and not _ours_algo(a, inst_id, side):
            continue   # r3.0：用户自己挂的算法单（没有对应仓位）也不碰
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
        for a in [x for x in algos_now
                  if x.get("posSide") == side and _f(x.get("slTriggerPx")) and _ours_algo(x, inst_id, side)]:
            cur = _f(a.get("sz")) or 0
            if abs(cur - p["pos"]) > 1e-9:
                # 同上：algo amend 也必须用 --instId 旗标（2026-11-28 06:15 修复）。
                ok, out = _okx("swap", "algo", "amend", "--instId", inst_id,
                               "--algoId", str(a.get("algoId")),
                               "--newSz", str(p["pos"]))
                if ok:
                    log(f"[{inst_id}] 止损单 {a.get('algoId')} 张数 {cur} -> {p['pos']}（跟随持仓）")
                else:
                    log(f"[{inst_id}] 止损单改张数失败 {a.get('algoId')}：{out[-200:]}")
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
            if abs(remaining - p["pos"]) > max(lot_sz * 0.5, 1e-9):
                prices = sorted({_f(o.get("px")) for o in lim if _f(o.get("px"))}
                                | {_f(x.get("tpTriggerPx")) for x in tp_algos},
                                reverse=(side == "short"))  # TP1 在前（离入场近的价格）
                log(f"[{inst_id}] {side} 仓止盈腿合计 {remaining} 张、持仓 {p['pos']} 张，按原价位 {prices[:2]} 重挂。")
                cancelled_all = True
                for o in lim:
                    ok, out = _okx("swap", "cancel", inst_id, "--ordId", str(o.get("ordId")))
                    cancelled_all = cancelled_all and ok
                for x in tp_algos:
                    ok, out = _okx("swap", "algo", "cancel", "--instId", inst_id, "--algoId", str(x.get("algoId")))
                    cancelled_all = cancelled_all and ok
                if cancelled_all and prices:
                    from pa_agent_bridge_live_soxl import split_tp as _split_tp
                    levels = _split_tp(p["pos"], prices[0], prices[1] if len(prices) > 1 else None, lot_sz)
                    ok_tp, how = place_tp_legs(inst_id, side, levels)
                    log(f"[{inst_id}] {side} 仓止盈重挂：{how if ok_tp else '未完成，下轮裸仓检查补挂'}")
                elif not cancelled_all:
                    log(f"[{inst_id}] {side} 仓止盈腿撤单有失败，本轮不重挂，下轮再对账。")
            continue  # 有限价止盈腿时不走下面条件单的逐腿跟随
        # TP 腿张数跟随（2026-11-28 复查 H2）：TP1 = 当前持仓一半，TP2 = 剩下的一半；
        # 只剩一条 TP 腿时（TP1 已成交）把它改成全部剩余持仓。TP 腿价格不动，只改张数。
        if lot_sz:
            from pa_agent_bridge_live_soxl import split_tp as _split_tp
            tp_list = sorted(
                [x for x in algos_now
                 if x.get("posSide") == side and _f(x.get("tpTriggerPx")) and is_system_order(x)],
                key=lambda a: _f(a.get("tpTriggerPx")),
                reverse=(side == "short"))  # TP1 在前（离入场近的价格）
            if len(tp_list) >= 2:
                targets = [s for _, s in _split_tp(p["pos"], 1, 1, lot_sz)][:2]
            elif len(tp_list) == 1:
                targets = [p["pos"]]
            else:
                targets = []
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
            rec = saved.get(key)
            if not rec or side in manual_sides:
                continue
            rec_entry = _f(rec.get("entry"))
            if rec_entry and p["avgPx"] and abs(rec_entry - p["avgPx"]) / p["avgPx"] > 0.02:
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


def move_sl_to_breakeven(inst_id: str, log):
    """保本移动（平仓设计 1）：TP1 成交一半后，剩下那半的止损移到入场价。
    判定：实时持仓张数 < state 记录的开仓张数 × 0.75（TP1 平了一半），且未移过。
    移完把 state 里的 sl 也改成入场价并记 breakeven=True，免得裸仓补挂又用回原止损。
    入场价优先用实际均价 avgPx。"""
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
        rec = saved.get(key)
        if not rec or rec.get("breakeven"):
            continue
        if position_owner(inst_id, p) != "system":
            continue   # r3.0：手动仓不管
        # state 记录属于上一笔单时不可信：入场价对不上当前均价（2% 外）就跳过，
        # 否则会拿旧仓的张数误判 TP1 是否成交——2026-11-28 复查发现。
        rec_entry = _f(rec.get("entry"))
        if rec_entry and p["avgPx"] and abs(rec_entry - p["avgPx"]) / p["avgPx"] > 0.02:
            continue
        entry = p["avgPx"] or _f(rec.get("entry"))
        orig_sz = _f(rec.get("sz")) or 0
        if not entry or not orig_sz:
            continue
        if p["pos"] >= orig_sz * 0.75:
            continue  # 还没到 TP1（一半没平），不动
        # 保本价必须在有效一侧：做多时入场价 < 现价（止损在现价下方），
        # 做空时入场价 > 现价。价格已回到入场价一侧时 OKX 会拒单（51278，
        # 如 LINK 2026-11-28 11:50 入场 9.225、现价 9.241 时移止损被拒），
        # 这次不动、也不记已保本，下轮价格回来再移。
        live = live_price(inst_id)
        if not live:
            # 2026-11-28 复查 L3：拿不到现价时不做保本移动（方向有效性无从判断），
            # 下轮再试；盲目改单会被 51278 拒掉，白跑一趟。
            log(f"[{inst_id}] 拿不到现价，跳过本轮保本移动。")
            continue
        if side == "long" and not (entry < live * 0.9995):
            log(f"[{inst_id}] 保本移动跳过：现价 {live} 已在入场价 {entry} 下方，"
                f"止损不动（下轮价格回来再移）。")
            continue
        if side == "short" and not (entry > live * 1.0005):
            log(f"[{inst_id}] 保本移动跳过：现价 {live} 已在入场价 {entry} 上方，"
                f"止损不动（下轮价格回来再移）。")
            continue
        algos_now = active_algos(inst_id)
        if algos_now is None:
            continue  # 查不到算法单，不知道止损单在哪，不动
        sl_algos = [a for a in algos_now
                    if a.get("posSide") == side and _f(a.get("slTriggerPx")) and _ours_algo(a, inst_id, side)]
        if not sl_algos:
            continue
        a = sl_algos[0]
        if abs((_f(a.get("slTriggerPx")) or 0) - entry) < 1e-9:
            rec["breakeven"] = True
            rec["sl"] = entry
            changed = True
            continue
        ok, out = _okx("swap", "algo", "amend", "--instId", inst_id,
                       "--algoId", str(a.get("algoId")),
                       "--newSlTriggerPx", str(entry), "--newSlOrdPx=-1")
        if ok:
            log(f"[{inst_id}] 保本移动：{side} 仓 TP1 已成交一半，止损 {a.get('slTriggerPx')} -> 入场价 {entry}")
            rec["sl"] = entry
            rec["breakeven"] = True
            changed = True
        else:
            log(f"[{inst_id}] 保本移动失败 {a.get('algoId')}：{out[-200:]}")
    if changed:
        state["positions"] = saved
        save_state(state)


def close_stale_positions(inst_id: str, log):
    """时间止损（平仓设计 3）：持仓超过 8 小时还没碰到 TP1（张数还是满仓），市价平掉。
    TP1 已成交过的（张数减半、已保本）不管，让它自己走到 TP2/止损。
    开仓时间只取持仓 cTime，拿不到就跳过本轮（不猜——2026-11-28 复查 L4：
    state 的 updated_at 是记录最后更新时间，晚于开仓，会低估仓龄）。"""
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
        rec = saved.get(key) or {}
        # state 记录属于上一笔单时不可信：入场价对不上当前均价（2% 外）就不用
        # 它的张数和时间，否则会误判 TP1 是否成交、误算持仓年龄。
        rec_entry = _f(rec.get("entry"))
        if rec_entry and p["avgPx"] and abs(rec_entry - p["avgPx"]) / p["avgPx"] > 0.02:
            rec = {}
        orig_sz = _f(rec.get("sz")) or 0
        if orig_sz and p["pos"] < orig_sz * 0.75:
            continue  # TP1 已成交，保本了，不管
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


def daily_realized_pnl(inst_ids: list[str]) -> float | None:
    """今天（北京时间 00:00 起）所有已平仓位的已实现盈亏之和（USDT，不含手续费）。
    查询失败返回 None（绝不可当成 0，否则熔断会在查不到记录时失明——
    2026-11-28 复查发现的同类缺陷）。"""
    cst = timezone(timedelta(hours=8))
    start = datetime.now(cst).replace(hour=0, minute=0, second=0, microsecond=0)
    start_ms = start.timestamp() * 1000
    total = 0.0
    rows = _ok_rows(_okx_json("account", "positions-history",
                              "--instType", "SWAP", "--limit", "100"))
    if rows is None:
        return None
    for row in rows:
        if row.get("instId") not in inst_ids:
            continue
        u_time = _f(row.get("uTime"))
        if u_time and u_time >= start_ms:
            total += _f(row.get("realizedPnl")) or 0
    return total


def recent_losing_closes(inst_id: str, hours: int = 2) -> int | None:
    """最近 hours 小时内该标的的亏损平仓次数（按平仓时间 uTime + 已实现 < 0）。
    2026-11-28 13:40 优化：5m 噪音里连续止损是绞肉机（SOXL 13:03–13:07 两连止损
    -0.64 / -0.89），2 次亏损平仓后暂停该标的开新仓，等亏损记录滑出窗口再恢复；
    防护照常跑。查询失败返回 None（绝不可当成 0，否则暂停会在查不到记录时失明）。"""
    now_ms = time.time() * 1000
    start_ms = now_ms - hours * 3600 * 1000
    n = 0
    rows = _ok_rows(_okx_json("account", "positions-history",
                              "--instType", "SWAP", "--limit", "100"))
    if rows is None:
        return None
    for row in rows:
        if row.get("instId") != inst_id:
            continue
        u_time = _f(row.get("uTime"))
        if u_time and u_time >= start_ms:
            if (_f(row.get("realizedPnl")) or 0) < 0:
                n += 1
    return n


def breaker_status(inst_ids: list[str], log) -> str:
    """每日熔断（r3.1 起分三种）：\"tripped\" 今天已实现盈亏 <= -DAILY_LOSS_LIMIT，当天不再开新仓；
    \"unknown\" 查不到平仓记录，保守处理本轮不开新仓（绝不能当成没亏过）；\"ok\" 正常。"""
    pnl = daily_realized_pnl(inst_ids)
    if pnl is None:
        log("熔断检查失败（查不到平仓记录），保守处理：本轮不开新仓。")
        return "unknown"
    log(f"今日已实现盈亏 {pnl:+.2f} USDT（熔断线 -{DAILY_LOSS_LIMIT:.0f}）")
    if pnl <= -DAILY_LOSS_LIMIT:
        log(f"熔断触发：今日已亏 {abs(pnl):.2f} USDT，今天不再开新仓。")
        return "tripped"
    return "ok"


def breaker_tripped(inst_ids: list[str], log) -> bool:
    """兼容旧调用：查不到记录也按熔断（不开新仓）。"""
    return breaker_status(inst_ids, log) != "ok"
