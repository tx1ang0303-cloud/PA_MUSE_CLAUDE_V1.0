#!/usr/bin/env python3
"""
PA Agent -> OKX 实盘永续桥接（dry-run 为默认，实盘专用）

多标的通用版（2026-11-28 04:31 起：SOXL / BTC / SOL）。
品种由 --inst-id / --symbol 指定，合约规格由 --ct-val / --lot-sz 指定。

配置（用户确认）：
  多空方向：由 PA 决策定（order_direction），桥接只执行、不改方向
  杠杆：不写死，按止损距离和信心动态定（dynamic_leverage）——
        止损紧（<1%）多 15x / 空 8x，1–2% 多 10x / 空 5x，
        2–3.5% 多 6x / 空 3x，>3.5% 多 3x / 空 2x；
        信心低于 FULL_LEVERAGE_MIN_CONFIDENCE 降一档（×0.7；2026-11-29 起验证期设为 101，即一律降档）；
        上限多 20x / 空 10x，下限多 3x / 空 2x
  对冲：账户是对冲模式，可同时持有多空；反向信号来时开成对冲仓，
        同方向已有仓位时不加仓（周期脚本里拦）
  每单固定保证金：多 40 USDT，空 20 USDT（--long-margin / --short-margin 可改）
  仓位模式：必须是对冲模式（hedge）才能同时持有多空，
        否则开空会先平多。本脚本默认不自动改仓位模式，
        只有加 --allow-hedge 时才会调用 set-position-mode。

安全规则（写死，不要轻易放宽）：
  1. 只认 terminal_outcome == "trade"，wait / reject 一律跳过。
  2. trade_confidence < 70 一律跳过（默认 70，可用 --min-confidence 改，不低于 50；
     Tier 2 预期单例外，周期给 Tier 2 传 40——2026-11-28 复查 L6：注释与实际行为不一致，
     日后勿按注释把桥接下限“修复”到 50，那会灭掉 Tier 2）
  3. entry / stop_loss / take_profit 任一缺失就跳过
  4. 只做 --inst-id 指定的品种，其他品种一律跳过
  5. 只做逐仓 isolated，绝不做全仓
  6. 下单前拿 OKX 实时价核对：限价单入场价偏离现价超过 2% 就跳过
     （用户 2026-11-28 11:49 全放宽，从 1% 放到 2%；防护的过期撤单偏离规则同步改）；
     市价执行（--force-market，Tier 1/2a 用）不设偏离上限，改成计划有效性校验：
     现价必须在止损和 TP1 之间，否则计划已失效，不做。
     注意：市价执行 2026-11-28 11:46 已停用（周期脚本不再传 --force-market），
     因实测 LINK 市价 9.226 成交时 TP1 只差 0.002，半仓立刻止盈出局。
     例外（2026-11-28 13:40 优化）：对冲单改市价执行（--force-market +
     --recompute-protection），保护单按实际成交价重算（风险取计划风险与
     成交价 0.3% 的较大值，TP1 2:1、TP2 3:1），跳过计划有效性校验。
     对冲单是保险、不是方向单，等回踩的限价对冲在下跌趋势里永远成交不了。
  7. 实盘执行必须同时加 --execute 和 --confirm-live，缺一个就是 dry-run
  8. 止盈分批：TP1 平一半，TP2 平剩下一半，止损全仓。
     2026-11-29 r2.4（用户批准）：止盈改成只减仓的 post_only 限价挂单（maker 0.02%），
     原来是条件单触发后市价成交（taker 0.05%）；止损仍是条件单市价（必须保证成交），先挂止损。
     某条止盈腿挂不上（价格已越过 TP 被交易所撤掉 / 下单失败），这条腿退回条件单市价止盈。
  9. 主单成交后才挂保护单；保护单挂好后把仓位信息写入 trade_state.json，
     供每轮的防护检查（裸仓补挂）使用
  10. 本脚本不保存、不打印任何 API Key / Secret / Passphrase，
      Key 只放在 ~/.okx/config.toml 的 live profile 里，由 okx CLI 读取

用法：
  dry-run（默认，只打印命令）：
    python3 pa_agent_bridge_live_soxl.py --decision headless_out_soxl/decision_summary.json
  真正执行（Key 建好、用户确认决策后才用）：
    python3 pa_agent_bridge_live_soxl.py --decision <decision.json> --execute --confirm-live [--allow-hedge]
"""
from __future__ import annotations

import argparse
import json
import os
import math
import subprocess
import sys
import time
from pathlib import Path
import rule_entry_trace as entry_trace

BASE = Path("/home/hatch/workspace/okx-demo-setup")
STATE_FILE = BASE / "trade_state.json"


def _write_state_atomic(state: dict):
    # 原子写（r3.15）：先写临时文件再 os.replace，进程在写一半时被杀（PA 超时 kill / 部署 / OOM）不会留下半个 JSON，
    # 否则下一轮 load_state 读成 {}，已成交仓的 plans / positions 全丢、保护单与止损失管。pid 后缀避免并发写撞车。
    tmp = STATE_FILE.with_name(STATE_FILE.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_FILE)
# 杠杆上限/下限；每单实际杠杆按止损距离和信心动态定（见 dynamic_leverage）
LONG_MAX_LEVER, LONG_MIN_LEVER = 50, 3  # 用户 2026-11-28 20:42：最大放宽到 50x（SOXL/MSTR 的 OKX 上限正好 50x，BTC/ETH 100x）
SHORT_MAX_LEVER, SHORT_MIN_LEVER = 25, 2   # r3.16（用户 2026-12-01“空单杠杆降一档”）：逼空尾部风险无上限，空单顶档 50→25
# 杠杆档位（止损距离上限, 杠杆）。r3.2（用户 2026-11-30 定“杠杆还是最高50倍，其他的倍数也适当加大”）：
# 最高 50 倍不变，其余档位上调约一半（多 15/10/6/3 → 25/15/10/5，空 8/5/3/2 → 12/8/5/3）。
LONG_LEV_TIERS = ((0.003, 50), (0.01, 25), (0.02, 15), (0.035, 10), (1.0, 5))
# r3.10（用户“那就按A来先……4%？”）：按风险定仓以后杠杆只决定占多少保证金（打到止损亏的钱由仓位大小定），空单档位和多单
# 一样（原来空 50/12/8/5/3），空单占的保证金减半；强平价仍要在止损 3 倍距离以外（下面的强平距离封顶）
SHORT_LEV_TIERS = ((0.003, 25), (0.01, 15), (0.02, 10), (0.035, 5), (1.0, 3))   # r3.16（用户“空单杠杆降一档”）：整体降一档（顶 50→25），LONG 不变
# 防爆仓（r3.2）：强平价至少在止损距离的 LIQ_STOP_MULTIPLE 倍以外。逐仓强平距离约 1/杠杆 − 维持保证金率，
# 维持保证金率按 LIQ_MMR_ALLOWANCE 保守估算；杠杆超过 1 / (LIQ_STOP_MULTIPLE × 止损距离 + LIQ_MMR_ALLOWANCE) 就降下来。
LIQ_STOP_MULTIPLE = 3
LIQ_MMR_ALLOWANCE = 0.01
# 防插针（r3.2，用户 2026-11-30 定“需要防止假空或者假多”）：币的止损、条件触发单按标记价格触发（标记价格
# 取多家交易所的指数，只在 OKX 上的插针不会触发）；股票合约正股休市时标记价格怎么走还没核实（冻住的话止损
# 永远不触发），先按最新成交价。止盈不改（插针碰到止盈是好事）。名单要和 auto_trade_cycle.POOL_STOCKS 一致（测试锁着）。
STOCK_PERP_SYMBOLS = frozenset({"SOXL", "TQQQ", "NVDA", "TSLA", "PLTR", "MSTR", "COIN", "QQQ", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "AVGO", "NFLX", "ORCL", "MU", "INTC", "TSM", "ARM", "SMCI", "SPY", "IWM", "HOOD", "CRCL", "MARA", "RIOT", "IREN", "GLXY", "BMNR", "SBET", "BABA", "UBER", "SHOP", "APP", "RDDT", "IONQ", "RKLB", "OKLO", "GME", "CRM", "ADBE", "QCOM", "TXN", "CSCO", "PYPL", "DIS", "BA", "PDD", "MRVL"})   # r3.8/r3.13 含候选（核心池 + EXTRA_STOCKS）


def trigger_px_type(inst_id: str) -> str:
    """止损 / 条件触发单用什么价格触发：币用标记价格（防插针），股票合约用最新成交价。"""
    return "last" if str(inst_id).split("-")[0].upper() in STOCK_PERP_SYMBOLS else "mark"
# 满档杠杆所需的最低信心（2026-11-29 审查）。信心低于它时杠杆 ×0.7。
# 原来写死 70：旧标尺下模型几乎打不到 70，所以实盘里所有单其实都是 ×0.7 的降档杠杆。
# PA 信心改成统一标尺后，强信号会打到 70–80，这些单会第一次拿到满档杠杆（杠杆变成 1.43 倍）。
# 验证期先设为不可达的 101，保持和改动前完全一样的实际杠杆；
# 等 Tier 1 的单统计出正期望，再按需改回 70–75。
FULL_LEVERAGE_MIN_CONFIDENCE = 101


def dynamic_leverage(is_long: bool, entry: float, sl: float, confidence, mult=1.0, max_lever=None):
    """按实际情况定杠杆（用户 2026-11-28 04:59：不写死 10x/3x）。
    逻辑：止损距离越紧，可用杠杆越高——因为同样保证金下，触及止损的亏损
    约 = 保证金 × 杠杆 × 止损距离，档位把单笔止损亏损控制在约 4.5–9 USDT
    （总额度 200 的约 2–4.5%）；信心低于 FULL_LEVERAGE_MIN_CONFIDENCE 再降一档（×0.7）。
    2026-11-28 20:42 用户定最大放宽到 50x：只给极紧止损（<0.3%）用 50x，
    其余档位不动——50x 配 0.3% 止损，亏损约 9 USDT（多）/ 4.5 USDT（空），
    仍在控制内；放宽 <1% 那档会直接把止损亏损翻倍，不做。
    2026-11-28 20:45 用户定按趋势强弱和波动率调杠杆：mult（周期算好传进来，
    趋势因子 × 波动因子，各 0.8–1.2，合计 0.64–1.44）先乘到档位杠杆上，
    再按信心降档，最后封顶/保底。mult 缺省 1.0（不调）。
    r3.2 起档位见 LONG_LEV_TIERS / SHORT_LEV_TIERS（多 50/25/15/10/5，空 50/12/8/5/3；上限 50x，下限多 3x / 空 2x），
    最后再按强平距离封顶：强平价至少在止损距离 LIQ_STOP_MULTIPLE 倍以外。"""
    dist = abs(entry - sl) / entry if entry else 0.05
    if is_long:
        tiers = LONG_LEV_TIERS
        cap, floor = LONG_MAX_LEVER, LONG_MIN_LEVER
    else:
        tiers = SHORT_LEV_TIERS
        cap, floor = SHORT_MAX_LEVER, SHORT_MIN_LEVER
    lev = next(l for d, l in tiers if dist <= d)
    try:
        lev = lev * float(mult or 1.0)
    except (TypeError, ValueError):
        pass
    if (confidence or 0) < FULL_LEVERAGE_MIN_CONFIDENCE:
        lev = max(floor, int(lev * 0.7))
    try:   # r3.8：交易所这个合约的最大杠杆（候选池里有的合约上限低于 50x）
        from brooks_rules import macro_trend_3r_profile_enabled
        if macro_trend_3r_profile_enabled():
            max_lever = min(int(max_lever or 20), 20)
        if max_lever and int(max_lever) >= 1:
            cap, floor = min(cap, int(max_lever)), min(floor, int(max_lever))
    except (TypeError, ValueError):
        pass
    lev = min(max(int(lev), floor), cap)
    # 防爆仓（r3.2）：强平价至少在止损距离 LIQ_STOP_MULTIPLE 倍以外；这一条优先于下限（宁可杠杆低）
    liq_cap = int(1.0 / (LIQ_STOP_MULTIPLE * dist + LIQ_MMR_ALLOWANCE)) if dist > 0 else cap
    return str(max(1, min(lev, liq_cap)))


def parse_float(v):
    try:
        if v is None or str(v).strip() == "":
            return None
        x = float(str(v).strip())
        return x if math.isfinite(x) else None   # r3.2 审查修正：NaN / inf 不当价格
    except (ValueError, TypeError):
        return None


def find_last(obj):
    """从 okx --json 输出里抠出 last 最新价，找不到返回 None。"""
    if isinstance(obj, dict):
        if "last" in obj:
            return parse_float(obj.get("last"))
        for v in obj.values():
            r = find_last(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_last(v)
            if r is not None:
                return r
    return None


def _okx_profile() -> str:
    return os.environ.get("PA_OKX_PROFILE", "").strip() or "live"


def okx_json(*args, timeout=30):
    try:
        r = subprocess.run(["okx", "--profile", _okx_profile(), "--json", *args],
                           capture_output=True, text=True, timeout=timeout)
        return json.loads(r.stdout)
    except Exception:
        return None


def live_price(inst_id: str):
    return find_last(okx_json("market", "ticker", inst_id))


def rule_market_quote(inst_id, is_long):
    """Most immediately executable side of the matching contract's top of book."""
    for row in query_rows("market", "ticker", inst_id) or []:
        if isinstance(row, dict) and row.get("instId") == inst_id:
            bid, ask = parse_float(row.get("bidPx")), parse_float(row.get("askPx"))
            if bid is not None and ask is not None and bid > ask > 0:
                return None
            px = ask if is_long else bid
            return px if px is not None and px > 0 else None
    return None


def mark_price(inst_id: str):
    """标记价格（r3.2）；查不到返回 None。"""
    rows = query_rows("market", "mark-price", "--instType", "SWAP", "--instId", inst_id)
    for r in rows or []:
        v = parse_float((r or {}).get("markPx"))
        if v:
            return v
    return None


def trigger_side_ok(inst_id: str, long: bool, entry: float, last, mark=None):
    """突破单的触发价必须还在现价和（按标记价格触发时）标记价格的外侧：做多在上方、做空在下方（r3.2 审查修正：
    交易所按“触发价在当前价上方还是下方”定触发方向，已经越过时追突破的单会变成“回落到入场价才买 / 卖”）。
    返回 (能不能挂, 用来比较的标记价格)；查不到标记价格按不能挂。"""
    mk = mark if mark is not None else (mark_price(inst_id) if trigger_px_type(inst_id) == "mark" else last)
    if last is None or mk is None:
        return False, mk
    bad = any((x >= entry) if long else (x <= entry) for x in (last, mk))
    return (not bad), mk


def leverage_ok(inst_id: str, pos_side: str, lever) -> bool:
    """设杠杆后核对交易所上这个方向的杠杆就是要的（r3.2 审查修正：设杠杆被拒时 CLI 退出码也可能是 0，单子会按上一笔
    留下的杠杆成交，防爆仓的杠杆上限就白算了）。查不到或对不上返回 False。"""
    rows = query_rows("swap", "get-leverage", "--instId", inst_id, "--mgnMode", "isolated")
    if rows is None:
        print("杠杆核对：查不到当前杠杆。", flush=True)
        return False
    got = [parse_float(r.get("lever")) for r in rows if isinstance(r, dict)
           and (r.get("posSide") in (pos_side, "", None, "net"))]
    got = [g for g in got if g]
    ok = any(abs(g - float(lever)) < 1e-9 for g in got)
    if not ok:
        print(f"杠杆核对：交易所上是 {got}，要的是 {lever}，不下单。", flush=True)
    return ok


def position_exists(inst_id: str, pos_side: str, timeout_s=60) -> bool:
    """轮询确认对应方向的仓位已成交（sz>0）。限价单未成交就返回 False。
    注意：okx --json 返回的是裸 JSON 数组，不是 {"data": [...]}。
    只确认有仓位，不核对张数（张数由 _actual_position_size 单独重读，见 H2）。"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        data = okx_json("account", "positions", "--instId", inst_id)
        entries = data if isinstance(data, list) else \
            (data.get("data") or [] if isinstance(data, dict) else [])
        for e in entries:
            if e.get("posSide") == pos_side and parse_float(e.get("pos")):
                return True
        time.sleep(10)
    return False


_LAST_CTIME: dict = {}


def _actual_position_size(inst_id: str, pos_side: str):
    """成交后重读该方向实际持仓张数。查不到返回 None。
    （2026-11-28 复查 H2：保护单和 state 必须用实际成交张数，不用计划张数。）"""
    try:
        data = okx_json("account", "positions", "--instId", inst_id)
        entries = data if isinstance(data, list) else \
            (data.get("data") or [] if isinstance(data, dict) else [])
        for e in entries:
            if e.get("posSide") == pos_side:
                _LAST_CTIME[(inst_id, pos_side)] = parse_float(e.get("cTime"))   # r3.2：保护记录要记开仓时间
                return parse_float(e.get("pos")) or 0.0
    except Exception:
        pass
    return None


def check_decision(d: dict, symbol: str, min_confidence: int):
    """返回 (ok, reason)。不通过就跳过，绝不下单。"""
    if d.get("symbol") not in (symbol, f"{symbol}-USDT", f"{symbol}-USDT-SWAP"):
        return False, f"symbol={d.get('symbol')}，不是 {symbol}，跳过"
    term = (d.get("stage2_terminal") or {}).get("outcome")
    if term != "trade":
        return False, f"terminal outcome={term}，不是 trade，跳过"
    dec = d.get("stage2_decision") or {}
    conf = dec.get("trade_confidence") or 0
    if conf < min_confidence:
        return False, f"trade_confidence={conf} < {min_confidence}，跳过"
    if not parse_float(dec.get("entry_price")):
        return False, "entry_price 缺失，跳过"
    if not parse_float(dec.get("stop_loss_price")):
        return False, "stop_loss_price 缺失，跳过"
    if not parse_float(dec.get("take_profit_price")):
        return False, "take_profit_price 缺失，跳过"
    if dec.get("order_type") == "不下单":
        return False, "order_type=不下单，跳过"
    if dec.get("order_direction") not in ("做多", "做空", "long", "short"):
        return False, f"order_direction={dec.get('order_direction')} 无法识别，跳过"
    return True, "校验通过"


def floor_lot(x: float, lot: float) -> float:
    if lot <= 0:
        return x
    # 2026-11-28 复查 L2：加 1e-9 epsilon，0.3/0.1=2.999… 时不被少算一手。
    return round(int(x / lot + 1e-9) * lot, 8)


DEFAULT_COST_LOSS_PCT = 0.0012   # r3.7：计划里没带亏损侧成本时按 0.12%（突破单市价进出的手续费 + 滑点）


def cost_loss_of(dec: dict) -> float:
    """计划的亏损侧成本（占名义价值的比例）；没有或不合理时用 DEFAULT_COST_LOSS_PCT。"""
    c = parse_float((dec or {}).get("cost_loss_pct"))
    return c if (c is not None and 0 <= c <= 0.01) else DEFAULT_COST_LOSS_PCT


def risk_sized_margin(is_long: bool, plan_entry, eff_entry, sl, lever, risk_usdt, max_margin=None,
                      cost_pct=None) -> float:
    """r3.7 按风险定仓（用户 2026-11-30“1%，批准r3.7”）：保证金 = 能亏的钱 ÷ (杠杆 × (止损距离 + 亏损侧成本))，
    不超过 max_margin。审查修正：在桥接里按实际下单用的价格和杠杆算（周期和桥接各取一次现价、正好落在杠杆分档两边时
    仓位会差好几倍）；止损距离按计划入场价和实际入场价里离止损远的那个算——追高时按实际价算，打到止损照样只亏
    risk_usdt；市价回落到计划价和止损之间时不放大仓位。算不出返回 0。"""
    try:
        pe, ee, s, r, lev = float(plan_entry), float(eff_entry), float(sl), float(risk_usdt), int(lever)
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(x) for x in (pe, ee, s, r)) or lev <= 0 or r <= 0 or pe <= 0 or ee <= 0:
        return 0.0
    ref = max(pe, ee) if is_long else min(pe, ee)
    if (ref <= s) if is_long else (ref >= s):
        return 0.0
    cost = cost_pct if (cost_pct is not None and 0 <= cost_pct <= 0.01) else DEFAULT_COST_LOSS_PCT
    margin = r / (lev * (abs(ref - s) / ref + cost))
    if max_margin is not None:
        try:
            margin = min(margin, max(float(max_margin), 0.0))
        except (TypeError, ValueError):
            pass
    return round(max(margin, 0.0), 6)


def too_close_to_stop(entry, sl, min_risk_pct) -> bool:
    """r3.7 审查修正：市价执行时现价离止损不到 min_risk_pct 就不追（几乎必然打止损，只剩手续费）。算不出按太近处理。"""
    try:
        e, s, m = float(entry), float(sl), float(min_risk_pct)
        return abs(e - s) / e < m - 1e-9   # 审查修正：100.00 / 99.70 正好 0.3% 不算太近
    except (TypeError, ValueError, ZeroDivisionError):
        return True


def loss_at_stop(sz: float, ct_val: float, entry: float, sl: float, cost_pct: float) -> float:
    """这笔仓打到止损（含亏损侧成本）大约亏多少 USDT。"""
    try:
        return round(float(sz) * float(ct_val) * (abs(float(entry) - float(sl)) + float(cost_pct) * float(entry)), 4)
    except (TypeError, ValueError):
        return 0.0


def size_from_margin(margin_usdt: float, lever: int, price: float,
                     ct_val: float, lot_sz: float) -> float:
    """保证金 -> 张数：张数 = 保证金×杠杆 / 价格 / 每张合约面值，向下取到 lot 倍数。"""
    if not price or price <= 0 or not ct_val:
        return 0.0
    return floor_lot(margin_usdt * lever / price / ct_val, lot_sz)


def stage_sizes(sz: float, n: int, lot_sz: float) -> list:
    """把 sz 平分成 n 段（r3.2 分段止损 / 止盈）：前 n-1 段各一份（按 lot 向下取整），最后一段拿余数；
    张数分不出 n 段时减段（最少一段）。"""
    n = max(1, int(n))
    while n > 1:
        part = floor_lot(sz / n, lot_sz)
        if part > 0:
            return [part] * (n - 1) + [round(sz - part * (n - 1), 8)]
        n -= 1
    return [sz]


def split_tps(sz: float, tps, lot_sz: float):
    """止盈分批（r3.2）：几个止盈价（离入场价由近到远，None 跳过）平分张数，最远那段拿余数；张数分不出那么多段时
    只用离入场价近的几个。返回 [(price, sz), ...]。"""
    prices = [p for p in (tps or []) if p]
    if not prices:
        return []
    sizes = stage_sizes(sz, len(prices), lot_sz)
    return list(zip(prices[:len(sizes)], sizes))


def split_tp(sz: float, tp1: float, tp2, lot_sz: float):
    """止盈分批（两段的旧接口，r2.4）：TP1 平一半，TP2 平剩下一半。返回 [(price, sz), ...]。"""
    return split_tps(sz, [tp1, tp2], lot_sz)


def sl_legs(sl: float, stages, sz: float, lot_sz: float) -> list:
    """分段止损（r3.2，碰价就平）：[(价, 张数), …]，前两段（离入场价近的在前）在前、结构止损 sl 在最后，平分张数、
    结构止损拿余数；张数分不出那么多段时只留离入场价近的内段（结构止损总在）。stages 为空就是原来的一张止损。"""
    inner = [p for p in (stages or []) if p]
    sizes = stage_sizes(sz, len(inner) + 1, lot_sz)
    return list(zip(inner[:len(sizes) - 1] + [sl], sizes))


def build_fallback_cmds(inst_id: str, pos_side: str, sl: float, tp_levels, legs=None):
    """分批挂单被拒时的退路：每段止盈、每段止损各一张条件单（legs 不给时止损是一张，张数 = 止盈合计）。"""
    is_long = pos_side == "long"
    side = "sell" if is_long else "buy"
    cmds = []
    for px, s in tp_levels:
        cmds.append(["okx", "--profile", _okx_profile(), "swap", "algo", "place",
                     "--instId", inst_id, "--side", side,
                     "--posSide", pos_side, "--ordType", "conditional",
                     "--sz", str(s), "--tdMode", "isolated", "--reduceOnly",
                     "--tpTriggerPx", str(px), "--tpOrdPx=-1"])
    total = round(sum(s for _, s in tp_levels), 8)
    for px, s in (legs or [(sl, total)]):
        cmds.append(["okx", "--profile", _okx_profile(), "swap", "algo", "place",
                     "--instId", inst_id, "--side", side,
                     "--posSide", pos_side, "--ordType", "conditional",
                     "--sz", str(s), "--tdMode", "isolated", "--reduceOnly",
                     "--slTriggerPx", str(px), "--slOrdPx=-1", f"--slTriggerPxType={trigger_px_type(inst_id)}"])
    return cmds


# ── 止盈限价挂单（2026-11-29 r2.4，用户批准「1和2都修改」）──────────────────────────
# 止盈用只减仓的 post_only 限价单挂在 TP 价上，成交按 maker 0.02%；原来是条件单触发后市价成交
# （taker 0.05%），盈利单一进一出 0.07% → 0.04%。止损仍是条件单触发后市价成交（必须保证成交）。
# post_only 单在价格已越过 TP 时会被交易所直接撤掉（它会吃单），这时这条腿退回条件单市价止盈
# （会立刻触发，等于按市价止盈）。改回 False 即恢复三张条件单（原来的做法）。
TP_LIMIT_ORDERS = True
TP_ORDER_STATES = ("live", "partially_filled")


def is_close_order(o: dict) -> bool:
    """平仓方向的挂单。多空双向持仓下 sell+long、buy+short 一定是平仓单；也认只减仓标记。"""
    if str(o.get("reduceOnly") or "").strip().lower() == "true":
        return True
    side, ps = o.get("side"), o.get("posSide")
    return (side == "sell" and ps == "long") or (side == "buy" and ps == "short")


def tp_limit_orders(rows, pos_side: str) -> list:
    """该方向挂着的止盈限价单：平仓方向的 limit / post_only，含部分成交。"""
    return [o for o in (rows or [])
            if o.get("posSide") == pos_side
            and (o.get("ordType") or "") in ("limit", "post_only")
            and (o.get("state") or "live") in TP_ORDER_STATES
            and is_close_order(o)]


def build_tp_limit_cmd(inst_id: str, pos_side: str, px: float, sz: float,
                       reduce_only: bool = True):
    side = "sell" if pos_side == "long" else "buy"
    cmd = ["okx", "--profile", _okx_profile(), "swap", "place",
           "--instId", inst_id, "--side", side, "--posSide", pos_side,
           "--ordType", "post_only", "--px", str(px), "--sz", str(sz), "--tdMode", "isolated"]
    if reduce_only:
        cmd.append("--reduceOnly")
    return cmd


def build_tp_algo_cmd(inst_id: str, pos_side: str, px: float, sz: float):
    side = "sell" if pos_side == "long" else "buy"
    return ["okx", "--profile", _okx_profile(), "swap", "algo", "place",
            "--instId", inst_id, "--side", side,
            "--posSide", pos_side, "--ordType", "conditional",
            "--sz", str(sz), "--tdMode", "isolated", "--reduceOnly",
            "--tpTriggerPx", str(px), "--tpOrdPx=-1"]


def build_sl_algo_cmd(inst_id: str, pos_side: str, sl: float, sz: float, td_mode: str = "isolated"):
    side = "sell" if pos_side == "long" else "buy"
    return ["okx", "--profile", _okx_profile(), "swap", "algo", "place",
            "--instId", inst_id, "--side", side,
            "--posSide", pos_side, "--ordType", "conditional",
            "--sz", str(sz), "--tdMode", td_mode, "--reduceOnly",
            "--slTriggerPx", str(sl), "--slOrdPx=-1", f"--slTriggerPxType={trigger_px_type(inst_id)}"]


def query_rows(*args):
    """OKX 查询的行列表；查询失败返回 None（绝不当成空列表）。"""
    rows = okx_json(*args)
    if isinstance(rows, list):
        return rows
    if isinstance(rows, dict) and rows.get("code") in (None, "0") and isinstance(rows.get("data"), list):
        return rows["data"]
    return None


def _px_near(a, b, tol: float) -> bool:
    a, b = parse_float(a), parse_float(b)
    return a is not None and b is not None and abs(a - b) <= tol


def place_tp_legs(inst_id: str, pos_side: str, levels, tick_sz: float = 0.0,
                  run=None, query=None, sleep=None):
    """挂止盈腿（r2.4）：每条腿先挂 post_only 限价单，确认挂上就用它；没挂上的腿退回条件单市价止盈。
    返回 (ok, 说明)。ok=False：有腿没挂上或无法确认（查询失败）——不重复挂，防护下一轮会核对补挂。"""
    run = run or run_cmd
    query = query or query_rows
    sleep = sleep or time.sleep
    tol = (tick_sz or 0.0) * 0.5 + 1e-9
    placed = []
    if TP_LIMIT_ORDERS:
        for px, sz in levels:
            ok = run(build_tp_limit_cmd(inst_id, pos_side, px, sz))
            if not ok:
                # CLI 若不认 --reduceOnly：去掉再试一次（多空双向持仓下 sell+long / buy+short 本身就是平仓单）
                ok = run(build_tp_limit_cmd(inst_id, pos_side, px, sz, reduce_only=False))
            if ok:
                placed.append(px)
    resting = []
    if placed:
        rows = None
        for _ in range(2):
            sleep(1.5)  # 等交易所处理：会吃单的 post_only 单会被立刻撤掉
            rows = query("swap", "orders", "--instId", inst_id)
            if rows is not None:
                break
        if rows is None:
            print("止盈挂单复查：查不到挂单，无法确认，防护下一轮核对。", flush=True)
            return False, "止盈挂单复查失败"
        resting = tp_limit_orders(rows, pos_side)
    done, fallback = [], []
    for px, sz in levels:
        if any(_px_near(o.get("px"), px, tol) for o in resting):
            done.append(f"限价 {px}")
            print(f"止盈限价挂单已挂上：{px} × {sz}", flush=True)
        else:
            fallback.append((px, sz))
    for px, sz in fallback:
        print(f"止盈退回条件单：{px} × {sz}（限价挂单没挂上，价格可能已越过 TP）", flush=True)
        if not run(build_tp_algo_cmd(inst_id, pos_side, px, sz)):
            print(f"止盈条件单也挂单失败：{px}", flush=True)
            return False, "止盈条件单挂单失败"
    if fallback:
        # 复查：run 只看进程退出码，OKX 拒单时 CLI 仍可能返回 0
        rows = query("swap", "algo", "orders", "--instId", inst_id)
        if rows is None:
            return False, "止盈条件单复查失败"
        legs = [e for e in rows if e.get("posSide") == pos_side
                and (e.get("state") or "effective") in ("effective", "live")]
        for px, sz in fallback:
            if not any(_px_near(e.get("tpTriggerPx"), px, tol) for e in legs):
                print(f"止盈条件单复查：{px} 不在，视为挂单失败。", flush=True)
                return False, "止盈条件单复查失败"
            done.append(f"条件单 {px}")
    return True, "、".join(done)


RUNNER_TAIL_FRAC = 1.0 / 3.0   # r3.26（#4）：强趋势 runner 单给末段留的尾仓比例（约 1/3，r3.18 的"让利润跑"那一段）


def runner_tail_lots(base_sz: float, lot_sz: float, runner) -> float:
    """r3.26.1（#4）：runner 单从（原始开仓）张数里留给末段 ATR 跟踪的尾仓张数；非 runner 或留不出整手返回 0。
    base_sz 用 state 记录里的开仓张数（只增不减），不随持仓缩小重算，保证尾仓是固定一块、每轮对账一致。
    trade_guard 的 attach_missing_oco / reconcile 和这里 place_protection 共用它，三处 TP 定量口径一致。"""
    if not runner:
        return 0.0
    try:
        t = floor_lot(float(base_sz) * RUNNER_TAIL_FRAC, lot_sz)
    except (TypeError, ValueError):
        return 0.0
    return t if 0 < t < float(base_sz) else 0.0

def place_protection(inst_id: str, pos_side: str, sz: float, sl: float,
                     tp1: float, tp2, lot_sz: float, execute: bool, tick_sz: float = 0.0,
                     tp3=None, stages=None, runner_tail_frac: float = 0.0):
    """挂保护单（r2.4）：先挂止损条件单（市价），再挂止盈腿（限价挂单，挂不上的腿退回条件单）。
    r3.2：止损按 stages 分段（碰价就平，各段平分张数、结构止损 sl 拿余数），止盈按 TP1 / TP2 / TP3 分段。
    r3.26（#4）：runner 单（上游 tp3=None、末段交给 protect_profits 的 ATR 跟踪）传 runner_tail_frac>0 时，
    先从仓位里扣出尾仓、只把剩余张数分给 tp1/tp2——否则 split_tps 把全仓分给两个 TP，两段成交后仓位=0、
    done>=2 的 ATR 跟踪无仓可跟，r3.18"让利润跑"从未真正生效。止损始终按全仓挂，尾仓不裸奔。
    返回 (ok, method)。dry-run 时只打印。
    注意：OCO + --tpLevel 在 OKX 服务端报 51000（tpTriggerPx error），
    conditional + tpLevel 会静默丢弃止盈腿（tpTriggerPx 为空，只剩止损），所以止损、止盈分开挂。"""
    tp_sz = sz
    if runner_tail_frac and runner_tail_frac > 0 and tp3 is None:
        tail = floor_lot(sz * runner_tail_frac, lot_sz)
        if 0 < tail < sz:
            tp_sz = round(sz - tail, 8)   # 尾仓不挂固定 TP，留给 protect_profits 按峰值回撤 ATR 跟踪
    levels = split_tps(tp_sz, [tp1, tp2, tp3], lot_sz)
    legs = sl_legs(sl, stages, sz, lot_sz)   # r3.26（#4）：止损覆盖全仓（含尾仓），不随 TP 减少而漏保护
    sl_cmds = [build_sl_algo_cmd(inst_id, pos_side, px, s) for px, s in legs]
    for c in sl_cmds:
        print("保护单（止损，条件单市价）：", " ".join(c), flush=True)
    for px, s in levels:
        how = "限价挂单，挂不上退回条件单" if TP_LIMIT_ORDERS else "条件单市价"
        cmd = build_tp_limit_cmd(inst_id, pos_side, px, s) if TP_LIMIT_ORDERS \
            else build_tp_algo_cmd(inst_id, pos_side, px, s)
        print(f"保护单（止盈，{how}）：", " ".join(cmd), flush=True)
    if not execute:
        return True, "dry-run"
    oks = [run_cmd(c) for c in sl_cmds]   # 每段都挂，不因为一段失败就停
    if not any(oks):
        print("止损单挂单失败：", " ".join(sl_cmds[-1]), flush=True)
        return False, "failed"
    ok_tp, how = place_tp_legs(inst_id, pos_side, levels, tick_sz)
    # 止损复查（2026-11-28 复查）：run_cmd 只看进程退出码，OKX 拒单时 CLI 仍可能返回 0，
    # 必须复查算法单确实存在，否则系统会误以为已保护。复查失败返回 False，防护下轮补挂。
    rows = query_rows("swap", "algo", "orders", "--instId", inst_id)
    if rows is None:
        print("保护单复查：查不到算法单，视为挂单失败。", flush=True)
        return False, "verify-failed"
    alg = [e for e in rows if e.get("posSide") == pos_side
           and (e.get("state") or "effective") in ("effective", "live")]
    # r3.2 审查修正：逐段按价位核对（交易所当场拒单时 CLI 退出码也可能是 0）；没挂上的那几段的张数挂到结构止损上，
    # 整笔仓始终有止损
    have = [parse_float(e.get("slTriggerPx")) for e in alg if parse_float(e.get("slTriggerPx"))]
    tol = (tick_sz or 0.0) * 0.5 + 1e-9
    miss = round(sum(s for px, s in legs if not any(abs(px - h) <= tol for h in have)), 8)
    if miss > 0:
        print(f"保护单复查：有 {miss} 张的止损段没挂上，改挂在结构止损 {sl}", flush=True)
        run_cmd(build_sl_algo_cmd(inst_id, pos_side, sl, miss))
        rows = query_rows("swap", "algo", "orders", "--instId", inst_id)
        alg = [e for e in (rows or []) if e.get("posSide") == pos_side
               and (e.get("state") or "effective") in ("effective", "live")]
    if not any(parse_float(e.get("slTriggerPx")) for e in alg):
        print("保护单复查：止损腿不在，视为挂单失败。", flush=True)
        return False, "verify-failed"
    # P2-1（r3.24 审计，防御性）：不只看"有没有止损腿"，还核对已挂止损张数合计 >= 持仓张数——某段静默挂失败
    # （含上面补挂 miss 也失败）会留部分裸仓，原来只判存在性，裸露张数在反向行情里无止损一路亏。容差半个 lot。
    covered = round(sum(parse_float(e.get("sz")) or 0 for e in alg if parse_float(e.get("slTriggerPx"))), 8)
    if sz and covered + ((lot_sz or 0) * 0.5 + 1e-9) < sz:
        print(f"保护单复查：止损覆盖 {covered} 张 < 持仓 {sz} 张（有裸露张数），视为未完成，防护下轮补挂。", flush=True)
        return False, "verify-undercovered"
    if not ok_tp:
        print(f"保护单复查：止损已挂，止盈未完成（{how}），防护下轮补挂。", flush=True)
        return False, "tp-incomplete"
    return True, f"止损条件单 {len(legs)} 段 + 止盈 {how}"


def round_tick(px: float, tick: float) -> float:
    """价格按 tick 取整（向下取整方向由调用方在 PA 计划里定好，这里只修掉
    超出 tick 精度的小数位，否则 OKX 会拒单；2026-11-28 动态选标的加入
    XRP（0.0001）/ DOGE（0.00001）后必须有这一步）。"""
    import math
    if not px or tick <= 0:
        return px
    decimals = max(0, -int(math.floor(math.log10(tick)))) if tick < 1 else 0
    return round(math.floor(px / tick + 1e-9) * tick, decimals)


def plan_still_valid(is_long: bool, live: float, sl: float,
                     tp1: float | None) -> tuple[bool, str]:
    """市价执行的计划有效性校验（代替 1% 偏离规则）：现价必须在止损和 TP1 之间，
    否则计划已经失效（跌破止损 / 涨过 TP1），不做。"""
    if is_long:
        if live <= sl:
            return False, f"现价 {live} 已跌破止损 {sl}，计划失效"
        if tp1 is not None and live >= tp1:
            return False, f"现价 {live} 已越过 TP1 {tp1}，计划失效"
    else:
        if live >= sl:
            return False, f"现价 {live} 已涨破止损 {sl}，计划失效"
        if tp1 is not None and live <= tp1:
            return False, f"现价 {live} 已跌破 TP1 {tp1}，计划失效"
    return True, "计划有效"


def build_commands(dec: dict, inst_id: str, long_margin: float,
                   short_margin: float, ct_val: float, lot_sz: float,
                   tick_sz: float = 0.01, force_market: bool = False,
                   live_px: float | None = None,
                   recompute_protection: bool = False,
                   lev_mult: float = 1.0, risk_usdt: float | None = None,
                   max_margin: float | None = None, max_lever: int | None = None):
    entry = round_tick(parse_float(dec.get("entry_price")), tick_sz)
    is_long = dec.get("order_direction") in ("做多", "long")
    sl = round_tick(parse_float(dec.get("stop_loss_price")), tick_sz)
    tp = round_tick(parse_float(dec.get("take_profit_price")), tick_sz)
    tp2 = round_tick(parse_float(dec.get("take_profit_price_2")), tick_sz)
    tp3 = round_tick(parse_float(dec.get("take_profit_price_3")), tick_sz)   # r3.2 第三段止盈（可能没有）
    stages = [round_tick(parse_float(x), tick_sz) for x in (dec.get("stop_stages") or [])]   # r3.2 前两段止损
    # 市价执行（用户 2026-11-28 11:42 全员 5m + 市价执行）：实际入场就是现价，
    # 杠杆和张数按现价到止损的距离算，state 里记的入场也用现价（实际成交价以 avgPx 为准）。
    eff_entry = round_tick(live_px, tick_sz) if (force_market and live_px) else entry
    if force_market and recompute_protection:
        # 对冲市价执行（2026-11-28 13:40 优化）：对冲单的意义是立刻对冲，不是等回踩，
        # 计划的止损止盈是按计划入场价算的，市价成交价一错位就失效（11:46 LINK 教训：
        # 市价 9.226 成交，计划 TP1 9.224 只差 0.002，半仓立刻止盈出局）。
        # 所以对冲单的保护单按实际成交价重算：风险取计划风险与 0.15% 下限的较大值，
        # TP1 2:1、TP2 3:1。2026-11-29 用户定改：原来 0.3% 下限会把止盈推太远
        # （计划风险 0.15% 时 TP1 到 0.6% 开外，够不着）；0.15% 与最小风险过滤
        # MIN_RISK_PCT 一致，等于直接用计划风险，不再额外推远。
        risk = max(abs(entry - sl), 0.0015 * eff_entry)
        if is_long:
            sl = round_tick(eff_entry - risk, tick_sz)
            tp = round_tick(eff_entry + 2 * risk, tick_sz)
            tp2 = round_tick(eff_entry + 3 * risk, tick_sz)
        else:
            sl = round_tick(eff_entry + risk, tick_sz)
            tp = round_tick(eff_entry - 2 * risk, tick_sz)
            tp2 = round_tick(eff_entry - 3 * risk, tick_sz)
        tp3, stages = None, []   # 保护单按成交价重算过：分段价位不再适用
    # r3.2：前两段止损只认严格在入场价和止损之间的（离入场价近的在前），第三段止盈只认在 TP2 外侧的
    stages = sorted({s for s in stages if s and ((sl < s < eff_entry) if is_long else (eff_entry < s < sl))},
                    reverse=is_long)[:2]
    if tp3 and tp2 and not ((tp3 > tp2) if is_long else (tp3 < tp2)):
        tp3 = None
    lever = dynamic_leverage(is_long, eff_entry, sl, dec.get("trade_confidence"),
                             mult=lev_mult, max_lever=max_lever)
    margin = long_margin if is_long else short_margin
    cost = cost_loss_of(dec)
    if risk_usdt:   # r3.7 按风险定仓：按这里实际用的价格和杠杆算
        margin = risk_sized_margin(is_long, entry, eff_entry, sl, int(lever), risk_usdt, max_margin, cost)
    sz = size_from_margin(margin, int(lever), eff_entry, ct_val, lot_sz)
    side = "buy" if is_long else "sell"
    pos_side = "long" if is_long else "short"
    ord_type = "market" if force_market else (
        "limit" if dec.get("order_type") in ("限价单", "突破单") else "market")
    cmds = []
    cmds.append(["okx", "--profile", _okx_profile(), "swap", "leverage",
                 "--instId", inst_id, "--lever", lever,
                 "--mgnMode", "isolated", "--posSide", pos_side])
    cmd = ["okx", "--profile", _okx_profile(), "swap", "place",
           "--instId", inst_id, "--side", side, "--posSide", pos_side,
           "--ordType", ord_type, "--sz", str(sz), "--tdMode", "isolated"]
    if ord_type == "limit":
        cmd += ["--px", str(entry)]
    cmds.append(cmd)
    return cmds, {"instId": inst_id, "side": side, "posSide": pos_side,
                  "lever": lever, "margin_usdt": margin, "sz": sz,
                  "risk_usdt": loss_at_stop(sz, ct_val, eff_entry, sl, cost),   # r3.7：打到止损约亏多少（含成本）
                  "entry_price": eff_entry, "stop_loss_price": sl,
                  "take_profit_price": tp, "take_profit_price_2": tp2,
                  "take_profit_price_3": tp3 if tp2 else None, "stop_stages": stages,
                  # r3.26.1（#4）：runner 端到端穿进 detail → record_protection/record_plan 存进 state → 对账/跟踪认得
                  "runner": bool(dec.get("runner")), "runner_atr": dec.get("runner_atr"),
                  "trade_confidence": dec.get("trade_confidence")}


def run_cmd(cmd):
    print("执行：", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    return r.returncode == 0


def record_protection(detail: dict):
    """保护单挂好后，把仓位保护信息写入 state，供每轮裸仓检查使用。"""
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8")) \
            if STATE_FILE.exists() else {}
    except Exception:
        state = {}
    positions = state.get("positions") or {}
    key = f"{detail['instId']}|{detail['posSide']}"
    positions[key] = {
        "instId": detail["instId"], "posSide": detail["posSide"],
        "sz": detail["sz"], "entry": detail["entry_price"],
        "sl": detail["stop_loss_price"],
        "tp1": detail["take_profit_price"],
        "tp2": detail.get("take_profit_price_2"),
        "tp3": detail.get("take_profit_price_3"),          # r3.2 分段
        "stages": list(detail.get("stop_stages") or []),
        "stages_placed": True,                             # 保护单是按分段挂的（防护不再补段）
        "runner": bool(detail.get("runner")), "runner_atr": detail.get("runner_atr"),   # r3.18：强趋势末段 ATR 跟踪
        "ctime": detail.get("ctime"),                      # r3.2 审查修正：按开仓时间认这条记录属于哪笔仓
        "tp_done": 0, "breakeven": False, "locked": False,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    state["positions"] = positions
    _write_state_atomic(state)


# ── 条件触发单入场（2026-11-29 r2.9，用户测试确认 CLI 支持）──────────────────────────────
# 规则引擎的突破单改挂交易所条件触发单：价格到入场价才按市价成交，同时附带止损（attachAlgoOrds），
# 成交那一刻止损就在；止盈在成交后由每轮防护按记录的计划挂限价单（同 r2.4）。
# 注意：值为负数的参数必须用等号连起来（--orderPx=-1），否则 CLI 把 -1 当成另一个选项（实测报错）。
def build_trigger_entry_cmd(inst_id: str, detail: dict):
    cmd = ["okx", "--profile", _okx_profile(), "--json", "swap", "algo", "place",
            "--instId", inst_id, "--tdMode", "isolated",
            "--side", detail["side"], "--posSide", detail["posSide"],
            "--ordType", "trigger", "--sz", str(detail["sz"]),
            f"--triggerPx={detail['entry_price']}", "--orderPx=-1",
            f"--slTriggerPx={detail['stop_loss_price']}", "--slOrdPx=-1",
            f"--triggerPxType={trigger_px_type(inst_id)}", f"--slTriggerPxType={trigger_px_type(inst_id)}"]
    if detail.get("trigger_client_id"):
        # The swap algo CLI maps --clOrdId to the REST algoClOrdId field.
        cmd += ["--clOrdId", detail["trigger_client_id"]]
    return cmd


def parse_algo_id(stdout: str):
    """从 --json 输出里取 algoId（成功的 sCode 为 0 或缺省）；取不到返回 None。"""
    return _parse_result_id(stdout, "algoId")


def parse_ord_id(stdout: str):
    """从 --json 输出里取 ordId（r3.0 区间单）；取不到返回 None。"""
    return _parse_result_id(stdout, "ordId")


def submit_rule_market_order(cmd, detail, dec):
    import range_order_intent as intent
    client_id, db = dec.get("market_client_id"), dec.get("market_send_db")
    if not client_id or not db or not intent.begin_send(db, client_id):
        print("缺少已持久化的轮询订单标识，或该标识已尝试发送。", flush=True)
        return None
    # Protect this entry at the exchange while the cycle correlates its fills.
    json_cmd = [*cmd[:3], "--json", *cmd[3:], "--clOrdId", client_id,
                f"--slTriggerPx={detail['stop_loss_price']}", "--slOrdPx=-1",
                f"--slTriggerPxType={trigger_px_type(detail['instId'])}"]
    print("执行：", " ".join(json_cmd), flush=True)
    submitted = entry_trace.clock()
    try:
        reply = subprocess.run(json_cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        entry_trace.event(dec, "cli_dispatch", "unknown", "market", submit_at=submitted)
        print(f"轮询市价单未取得提交回执：{exc}", flush=True)
        return False
    replied = entry_trace.clock()
    order_id = intent.confirmed_order_id(reply.stdout, client_id) if reply.returncode == 0 else None
    rejected = intent.definite_rejection(reply.stdout, client_id)
    intent.settle(db, client_id, order_id, rejected=rejected)
    entry_trace.event(dec, "cli_dispatch", "accepted" if order_id else "rejected" if rejected else "unknown",
                      "market", submit_at=submitted, reply_at=replied)
    if not order_id:
        print(f"轮询市价单未取得有效 ordId：{(reply.stdout or '')[-500:]} {(reply.stderr or '')[-300:]}", flush=True)
        return False
    print(f"交易所已受理轮询市价单 {order_id}", flush=True)
    return order_id


def _parse_result_id(stdout: str, key: str):
    try:
        data = json.loads(stdout)
    except (TypeError, ValueError):
        return None
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("data") or []
    else:
        rows = []
    for row in rows:
        if isinstance(row, dict) and row.get(key) and str(row.get("sCode") or "0") == "0":
            return str(row[key])
    return None


def place_trigger_entry(inst_id: str, detail: dict, run=None):
    """挂条件触发单；返回 algoId 或 None。run 用于测试替换（输入命令，返回 stdout）。"""
    cmd = build_trigger_entry_cmd(inst_id, detail)
    print("触发单：", " ".join(cmd), flush=True)
    client_id = detail.get("trigger_client_id")
    if client_id:
        import range_order_intent as intent
        if not intent.begin_send(detail["trigger_intent_db"], client_id):
            print("条件单发送意图已进入核对或关闭，停止重复提交。", flush=True)
            return None
        # The process can disappear after OKX accepts the request, before its reply.
        record_plan(detail)
    submitted = entry_trace.clock()
    if run is None:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            entry_trace.event(detail, "cli_dispatch", "unknown", "trigger", submit_at=submitted)
            raise
        replied = entry_trace.clock()
        out = r.stdout or ""
        if r.stderr:
            print(r.stderr[-500:], file=sys.stderr)
    else:
        out = run(cmd)
        replied = entry_trace.clock()
    if client_id:
        from rule_trigger_receipt import placement
        algo_id, rejected = placement(out, client_id, inst_id, detail["posSide"])
        intent.settle(detail["trigger_intent_db"], client_id, algo_id, rejected=rejected)
        entry_trace.event(detail, "cli_dispatch", "accepted" if algo_id else "rejected" if rejected else "unknown",
                          "trigger", submit_at=submitted, reply_at=replied)
    else:
        algo_id = parse_algo_id(out)
    if not algo_id:
        print(f"触发单挂单失败：{out[-500:]}", flush=True)
    return algo_id


# ── 区间单入场（2026-11-30 r3.0）──────────────────────────────────────────────────────────────
# 区间系统在区间两头挂只做挂单（post_only）的限价单，同时附带止损（attachAlgoOrds，同 r2.9 的触发单）：
# 成交那一刻止损就在；止盈在成交后由每轮防护按计划挂（TP1 区间中线，TP2 对面边缘——也就是反手单的价位）。
# post_only 在价格已越过挂单价时会被交易所直接撤掉（它会吃单），周期下一轮发现没挂上会重挂。
def build_range_entry_cmd(inst_id: str, detail: dict):
    cmd = ["okx", "--profile", _okx_profile(), "--json", "swap", "place",
            "--instId", inst_id, "--tdMode", "isolated",
            "--side", detail["side"], "--posSide", detail["posSide"],
            "--ordType", "post_only", "--px", str(detail["entry_price"]), "--sz", str(detail["sz"]),
            f"--slTriggerPx={detail['stop_loss_price']}", "--slOrdPx=-1",
            f"--slTriggerPxType={trigger_px_type(inst_id)}"]
    if detail.get("range_client_id"):
        cmd += ["--clOrdId", detail["range_client_id"]]
    return cmd


def place_range_entry(inst_id: str, detail: dict, run=None):
    """挂区间单；返回 ordId 或 None。run 用于测试替换（输入命令，返回 stdout）。"""
    cmd = build_range_entry_cmd(inst_id, detail)
    print("区间单：", " ".join(cmd), flush=True)
    client_id = detail.get("range_client_id")
    if client_id:
        import range_order_intent as intent
        path = detail["range_intent_db"]
        if not intent.begin_send(path, client_id):
            print("区间单发送意图已关闭或正在核对，停止重复发送。", flush=True)
            return None
    if run is None:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out = r.stdout or ""
        if r.stderr:
            print(r.stderr[-500:], file=sys.stderr)
    else:
        out = run(cmd)
    ord_id = intent.confirmed_order_id(out, client_id) if client_id else parse_ord_id(out)
    if client_id:
        intent.settle(path, client_id, ord_id, rejected=intent.definite_rejection(out, client_id))
    if not ord_id:
        print(f"区间单挂单失败：{out[-500:]}", flush=True)
    return ord_id


def record_plan(detail: dict):
    """下单时就把计划记入 state，供防护补挂时取用（2026-11-29 修复）。
    之前只在成交挂保护单后才记 state，限价单两轮之间成交时，防护只能用
    “最新决策”的价位——跟下单的计划完全是两回事，ETH 空单因此止盈被推远。
    按订单记：键 = 标的|方向|入场价，入场价唯一对应一笔单；防护按入场价取用。"""
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8")) \
            if STATE_FILE.exists() else {}
    except Exception:
        state = {}
    plans = state.get("plans") or {}
    key = f"{detail['instId']}|{detail['posSide']}|{detail['entry_price']}"
    plans[key] = {
        "instId": detail["instId"], "posSide": detail["posSide"],
        "entry": detail["entry_price"],
        "sl": detail["stop_loss_price"],
        "tp1": detail["take_profit_price"],
        "tp2": detail.get("take_profit_price_2"),
        "tp3": detail.get("take_profit_price_3"),          # r3.2 分段（成交后防护按计划补段）
        "stages": list(detail.get("stop_stages") or []),
        "runner": bool(detail.get("runner")), "runner_atr": detail.get("runner_atr"),   # r3.18：强趋势末段 ATR 跟踪
        "placed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if detail.get("market_order_id"):
        plans[key]["market_order_id"] = detail["market_order_id"]
        plans[key]["cTime"] = detail["ctime"]
    state["plans"] = plans
    _write_state_atomic(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", required=True, help="decision_summary.json 路径")
    ap.add_argument("--inst-id", default="SOXL-USDT-SWAP")
    ap.add_argument("--symbol", default="SOXL")
    ap.add_argument("--ct-val", type=float, default=1.0, help="每张合约面值（基础币）")
    ap.add_argument("--lot-sz", type=float, default=0.01)
    ap.add_argument("--tick-sz", type=float, default=0.01, help="最小价格变动单位，入场/止损/止盈按它取整")
    ap.add_argument("--min-confidence", type=int, default=70)
    ap.add_argument("--long-margin", type=float, default=10.0)
    ap.add_argument("--short-margin", type=float, default=5.0)
    ap.add_argument("--lev-mult", type=float, default=1.0,
                    help="杠杆倍数（周期按趋势强弱×波动率算好传进来，默认 1.0；"
                         "只调倍数，不改档位和上限 50x）")
    ap.add_argument("--max-lever", type=int, default=None, help="r3.8：交易所这个合约的最大杠杆（杠杆不超过它）")
    ap.add_argument("--risk-usdt", type=float, default=None,
                    help="r3.7 按风险定仓：打到止损最多亏多少 USDT（含成本）；给了就不用 --long/short-margin")
    ap.add_argument("--max-margin", type=float, default=None, help="r3.7：这一单最多用多少保证金（单笔上限、总额度剩余、可用余额）")
    ap.add_argument("--min-risk-pct", type=float, default=None,
                    help="r3.7：市价执行时现价离止损不到这个比例就不追")
    ap.add_argument("--rule-market-max-chase-r", type=float, default=None,
                    help="仅用于规则轮询市价入场：主单提交前按买一/卖一重验触发价、追价、RR 和扣费期望")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--confirm-live", action="store_true",
                    help="二次确认：真的要下实盘单")
    ap.add_argument("--allow-hedge", action="store_true",
                    help="允许把仓位模式改成 hedge（同时持多空才需要）")
    ap.add_argument("--force-market", action="store_true",
                    help="市价执行（Tier 1/2a 用，用户 2026-11-28 11:42 定）："
                         "不论 PA 计划是限价单还是突破单，一律按现价市价进场；"
                         "杠杆按现价到止损的距离算；1% 偏离规则改成计划有效性校验")
    ap.add_argument("--trigger-entry", action="store_true",
                    help="条件触发单入场（r2.9）：价格到入场价才按市价成交，同时附带止损；止盈在成交后由每轮防护挂。"
                         "成功时输出 TRIGGER_ALGO_ID=<algoId>")
    ap.add_argument("--trigger-client-id")
    ap.add_argument("--trigger-intent-db")
    ap.add_argument("--range-client-id")
    ap.add_argument("--range-intent-db")
    ap.add_argument("--range-entry", action="store_true",
                    help="区间单入场（r3.0）：只做挂单的限价单，同时附带止损；不等成交，止盈在成交后由每轮防护挂。"
                         "成功时输出 RANGE_ORD_ID=<ordId>")
    ap.add_argument("--recompute-protection", action="store_true",
                    help="对冲市价执行时按实际成交价重算保护单（2026-11-28 13:40 优化）："
                         "只和 --force-market 联用；风险取计划风险与成交价 0.3% 的较大值，"
                         "TP1 2:1、TP2 3:1；跳过计划有效性校验（计划价位已过期，保护单按成交价算）")
    args = ap.parse_args()
    if bool(args.trigger_client_id) != bool(args.trigger_intent_db) or (args.trigger_client_id and not args.trigger_entry):
        ap.error("条件单客户端号和发送意图数据库须成对用于 --trigger-entry")
    if bool(args.range_client_id) != bool(args.range_intent_db) or (args.range_client_id and not args.range_entry):
        ap.error("区间客户端订单号和发送意图数据库须成对用于区间单")
    rule_market = args.rule_market_max_chase_r is not None
    if rule_market and (not args.force_market or args.range_entry or args.trigger_entry or args.recompute_protection):
        ap.error("--rule-market-max-chase-r 仅适用于普通 --force-market 轮询入场")

    execute = args.execute and args.confirm_live
    if args.execute and not args.confirm_live:
        print("只加了 --execute，没加 --confirm-live：按 dry-run 处理，不下单。", flush=True)
    print("dry-run 模式：只打印命令，不下单。" if not execute
          else f"⚠️  实盘执行模式：{args.inst_id}，逐仓。", flush=True)

    d = json.loads(Path(args.decision).read_text(encoding="utf-8"))
    ok, reason = check_decision(d, args.symbol, args.min_confidence)
    dec = d.get("stage2_decision") or {}
    print(f"{d.get('symbol')} {dec.get('order_direction')} "
          f"{dec.get('order_type')} 信心={dec.get('trade_confidence')} -> {reason}",
          flush=True)
    if not ok:
        entry_trace.event(dec, "preflight_skip", "decision_invalid")
        return 0

    if args.allow_hedge:
        hedge_cmd = ["okx", "--profile", _okx_profile(), "account", "set-position-mode",
                     "--posMode", "hedge"]
        print("仓位模式：", " ".join(hedge_cmd), flush=True)
        if execute:
            run_cmd(hedge_cmd)
    else:
        print("注意：未加 --allow-hedge，不改仓位模式。"
              "若账户是净头寸模式，开反向单会先平掉同方向仓位。", flush=True)

    # 市价执行要先拿实时价：杠杆/张数按现价到止损算，拿不到价就不做。
    live_px = None
    if args.force_market:
        live_px = live_price(args.inst_id)
        if live_px is None:
            print("市价执行拿不到实时价，保守跳过，不下单。", flush=True)
            entry_trace.event(dec, "preflight_skip", "missing_quote")
            return 0
        print(f"市价执行：实时价 {live_px}（计划入场 {dec.get('entry_price')}）", flush=True)
    def commands_at(price, max_lever):
        return build_commands(dec, args.inst_id, args.long_margin, args.short_margin, args.ct_val,
                              args.lot_sz, args.tick_sz, force_market=args.force_market, live_px=price,
                              recompute_protection=args.recompute_protection, lev_mult=args.lev_mult,
                              risk_usdt=args.risk_usdt, max_margin=args.max_margin, max_lever=max_lever)

    cmds, detail = commands_at(live_px, args.max_lever)
    # The scheduler reads this JSON to record actual sized margin and risk.
    # A polled entry publishes the detail built from the final executable quote.
    if not rule_market or not execute:
        print("决策详情：", json.dumps(detail, ensure_ascii=False), flush=True)
    if (args.risk_usdt and args.min_risk_pct and args.force_market and not args.recompute_protection
            and too_close_to_stop(detail["entry_price"], detail["stop_loss_price"], args.min_risk_pct)):
        print(f"现价 {detail['entry_price']} 离止损 {detail['stop_loss_price']} 不到 {args.min_risk_pct:.2%}，"
              "不追（r3.7 审查修正：几乎必然打止损，只剩手续费）。", flush=True)
        entry_trace.event(dec, "preflight_skip", "stop_too_near")
        return 0
    if detail["sz"] <= 0:
        print("算出的张数 <= 0（保证金相对价格太小），跳过，不下单。", flush=True)
        entry_trace.event(dec, "preflight_skip", "size_zero")
        return 0
    if execute:
        if args.force_market and not args.recompute_protection:
            # 计划有效性校验（代替 1% 偏离规则）：现价必须在止损和 TP1 之间。
            # 对冲重算模式跳过：保护单按成交价重算，计划价位是否过期不重要，
            # 方向信号本身是本轮新鲜 PA 给的。
            ok_v, why_v = plan_still_valid(
                detail["posSide"] == "long", live_px,
                detail["stop_loss_price"], detail["take_profit_price"])
            print(f"计划有效性：{why_v}", flush=True)
            if not ok_v:
                print("计划已失效，跳过，不下单。", flush=True)
                entry_trace.event(dec, "preflight_skip", "plan_invalid")
                return 0
        elif not args.force_market and not args.range_entry:
            # 规则 6：拿 OKX 实时价核对，入场价偏离现价超过 1% 就跳过
            # （r3.1：区间单是挂在区间边缘等成交的只做挂单，离现价远是正常的，不受这条限制）
            px = live_price(args.inst_id)
            entry = detail["entry_price"]
            if px is None:
                print("拿不到实时价，保守跳过，不下单。", flush=True)
                entry_trace.event(dec, "preflight_skip", "missing_quote")
                return 0
            dev = abs(entry - px) / px
            print(f"实时价 {px}，入场价 {entry}，偏离 {dev:.2%}", flush=True)
            if dev > 0.02:
                print("偏离超过 2%，跳过，不下单。", flush=True)
                entry_trace.event(dec, "preflight_skip", "price_deviation")
                return 0
            if args.trigger_entry:
                ok_side, mk = trigger_side_ok(args.inst_id, detail["posSide"] == "long", entry, px)
                if not ok_side:
                    print(f"触发单不挂：现价 {px}、标记价格 {mk} 已在入场价 {entry} 另一侧（或查不到标记价格），"
                          "交易所会把突破单当成回落单。", flush=True)
                    entry_trace.event(dec, "preflight_skip", "trigger_side")
                    return 0
    if args.range_entry:
        if args.range_client_id:
            detail.update(range_client_id=args.range_client_id, range_intent_db=args.range_intent_db)
        # r3.0：设杠杆 → 挂只做挂单的区间单（附带止损）→ 记下单计划（成交后防护按计划挂止盈）。不等成交。
        print("OKX 命令：", " ".join(cmds[0]), flush=True)
        print("区间单（预览）：", " ".join(build_range_entry_cmd(args.inst_id, detail)), flush=True)
        if not execute:
            print("dry-run：未下单。", flush=True)
            return 0
        if not run_cmd(cmds[0]) or not leverage_ok(args.inst_id, detail["posSide"], detail["lever"]):
            print("杠杆设置失败，停止，不挂区间单。", flush=True)
            return 0
        ord_id = place_range_entry(args.inst_id, detail)
        if not ord_id:
            return 0
        record_plan(detail)
        print(f"区间单已挂：{detail['side']} {detail['sz']} 张 @ {detail['entry_price']}（只做挂单），"
              f"附带止损 {detail['stop_loss_price']}；成交后每轮防护按计划挂止盈。", flush=True)
        print(f"RANGE_ORD_ID={ord_id}", flush=True)
        return 0
    if args.trigger_entry:
        if args.trigger_client_id:
            detail.update(trigger_client_id=args.trigger_client_id, trigger_intent_db=args.trigger_intent_db)
            if dec.get("_entry_trace"):
                detail["_entry_trace"] = dec["_entry_trace"]
        # r2.9：设杠杆 → 挂条件触发单（附带止损）→ 记下单计划（成交后防护按计划挂止盈）。不在这里挂保护单。
        print("OKX 命令：", " ".join(cmds[0]), flush=True)
        print("触发单（预览）：", " ".join(build_trigger_entry_cmd(args.inst_id, detail)), flush=True)
        if not execute:
            print("dry-run：未下单。", flush=True)
            return 0
        if not run_cmd(cmds[0]) or not leverage_ok(args.inst_id, detail["posSide"], detail["lever"]):
            print("杠杆设置失败，停止，不挂触发单。", flush=True)
            entry_trace.event(dec, "preflight_skip", "leverage_unverified")
            return 0
        algo_id = place_trigger_entry(args.inst_id, detail)
        if not algo_id:
            return 0
        if not args.trigger_client_id:
            record_plan(detail)
        print(f"触发单已挂：价格到 {detail['entry_price']} 按市价成交，附带止损 {detail['stop_loss_price']}；"
              "成交后每轮防护按计划挂止盈。", flush=True)
        print(f"TRIGGER_ALGO_ID={algo_id}", flush=True)
        return 0
    for c in (cmds[:1] if rule_market and execute else cmds):
        print("OKX 命令：", " ".join(c), flush=True)
    if execute:
        # 顺序执行：设杠杆 -> 主单 ->（确认成交后）-> 保护单
        # 主单若是限价单未成交，绝不挂保护单，否则可能在没有仓位的情况下挂出反向单
        for i, c in enumerate(cmds):
            if i == 1 and rule_market:
                from brooks_rules import MIN_STOP_PCT, rule_market_quote_rejection
                is_long = detail["posSide"] == "long"
                entry = parse_float(dec.get("entry_price"))
                px = rule_market_quote(args.inst_id, is_long)
                reason = rule_market_quote_rejection(
                    is_long, entry, detail["stop_loss_price"], detail["take_profit_price"], px,
                    args.rule_market_max_chase_r, cost_win_pct=dec.get("cost_win_pct"),
                    cost_loss_pct=dec.get("cost_loss_pct"),
                    entry_profile=dec.get("entry_profile"),
                    min_stop_pct=args.min_risk_pct if args.min_risk_pct is not None else MIN_STOP_PCT)
                if reason:
                    print(f"规则轮询最终报价检查：{reason}", flush=True)
                    entry_trace.event(dec, "preflight_skip", entry_trace.withdraw_reason(reason))
                    return 0
                offset = px - entry if is_long else entry - px
                triggered = offset <= 0 if dec.get("pullback") else offset >= 0
                if not triggered:
                    print(f"可成交报价 {px} 已离开计划入场 {entry} 的触发一侧，跳过。", flush=True)
                    entry_trace.event(dec, "preflight_skip", "trigger_side")
                    return 0
                # Never assume a different account leverage after verification.
                # A tighter risk cap can require lower leverage at the new price.
                verified_lever = int(detail["lever"])
                final_cmds, detail = commands_at(px, verified_lever)
                if not math.isclose(detail["entry_price"], px, rel_tol=0, abs_tol=math.ulp(px)):
                    print("盘口报价与合约价格步长不一致，停止，不下主单。", flush=True)
                    entry_trace.event(dec, "preflight_skip", "invalid_tick")
                    return 0
                if int(detail["lever"]) != verified_lever or detail["sz"] <= 0:
                    print("最终报价需要更低杠杆或可开张数不足，停止，不下主单。", flush=True)
                    entry_trace.event(dec, "preflight_skip", "sizing_failed")
                    return 0
                c = final_cmds[1]
                print("决策详情：", json.dumps(detail, ensure_ascii=False), flush=True)
            ok_run = submit_rule_market_order(c, detail, dec) if i == 1 and rule_market else run_cmd(c)
            if i == 0 and (not ok_run or not leverage_ok(args.inst_id, detail["posSide"], detail["lever"])):
                # 2026-11-28 复查 M4：杠杆设置失败不能静默忽略，否则主单按账户现有杠杆执行，实际保证金会被
                # 放大（计划 15x、实际 3x 时 40 USDT 的单实际占用 200 USDT）。设不上杠杆就不下单。
                # r3.26（GPT 执行审查 #1）：原判据是 `ok_run and not leverage_ok`，只拦「命令成功但回读不符」；
                # 设杠杆命令本身失败（ok_run=False）时短路跳过、循环继续下了主单。这里改成「命令失败 或 回读不符」
                # 都停——所有入场路径共用此检查，设杠杆失败/超时/回读失败/回读不符时主单调用次数必须为零。
                print("杠杆设置失败（命令失败或回读不符），停止，不下主单。", flush=True)
                entry_trace.event(dec, "preflight_skip", "leverage_unverified")
                return 0
            if i == 1:  # 主单刚下完
                if not ok_run:
                    print("主单下单失败，停止，不挂止盈止损。", flush=True)
                    return 0
                if rule_market:
                    print(f"RULE_MARKET_ORD_ID={ok_run}", flush=True)
                    print("RULE_MARKET_SUBMITTED=1", flush=True)
                    return 0
                # 2026-11-29 修复：下单成功就记计划（不管 60 秒内成没成交），
                # 否则限价单两轮之间成交时，防护没有原计划可取，只能用最新决策。
                record_plan(detail)
                print("下单计划已记入 trade_state.json（防护补挂时按入场价取用）。", flush=True)
                if not position_exists(args.inst_id, detail["posSide"]):
                    print("主单 60 秒内未成交，停止，不挂止盈止损。"
                          "每轮的防护检查会在它成交后补挂保护单。", flush=True)
                    return 0
                print("主单已成交，继续挂保护单。", flush=True)
        # 2026-11-28 复查 H2：保护单和 state 一律按实际成交张数，不按计划张数——
        # 部分成交时按计划全量挂，TP 腿超额且永不纠正，state 的张数还会让保本/
        # 时间止损误判。查不到实际张数时沿用计划张数，防护下轮会纠正。
        actual_sz = _actual_position_size(args.inst_id, detail["posSide"])
        if actual_sz is None:
            print("成交后查不到持仓张数，保护单按计划张数挂，防护下轮会纠正。", flush=True)
        else:
            if abs(actual_sz - detail["sz"]) > 1e-9:
                print(f"实际成交 {actual_sz} 张（计划 {detail['sz']} 张），"
                      f"保护单按实际张数挂。", flush=True)
            detail["sz"] = actual_sz
            detail["ctime"] = _LAST_CTIME.get((args.inst_id, detail["posSide"]))
        ok_prot, method = place_protection(
            args.inst_id, detail["posSide"], detail["sz"],
            detail["stop_loss_price"], detail["take_profit_price"],
            detail.get("take_profit_price_2"), args.lot_sz, execute=True,
            tick_sz=args.tick_sz, tp3=detail.get("take_profit_price_3"), stages=detail.get("stop_stages"),
            runner_tail_frac=(RUNNER_TAIL_FRAC if detail.get("runner") else 0.0))
        if ok_prot or method == "tp-incomplete":
            # r3.2 审查修正：止损复查通过就写记录（止盈没挂全由防护下轮补）；不写的话防护看到腿都在会一直跳过，
            # 这笔仓就永远不保本、TP1 之后还会被时间止损平掉
            record_protection(detail)
            print(f"保护单已挂（{method}），仓位信息已记入 trade_state.json。", flush=True)
        else:
            print("保护单挂单失败！仓位暂时没有止盈止损，"
                  "每轮防护检查会重试补挂；请留意。", flush=True)
    else:
        place_protection(args.inst_id, detail["posSide"], detail["sz"],
                         detail["stop_loss_price"], detail["take_profit_price"],
                         detail.get("take_profit_price_2"), args.lot_sz,
                         execute=False, tick_sz=args.tick_sz, tp3=detail.get("take_profit_price_3"),
                         stages=detail.get("stop_stages"),
                         runner_tail_frac=(RUNNER_TAIL_FRAC if detail.get("runner") else 0.0))
        print("dry-run：未下单。确认无误后加 --execute --confirm-live 再跑。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
