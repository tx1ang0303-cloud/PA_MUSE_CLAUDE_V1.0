"""r3.8 候选池（用户 2026-11-30“现在不再消耗token的情况下，币和票都可以放到5个吧，加大资金利用率”“标的的候选池也应该大一些”
“你自行审查优化，按最优版本调整”“调整完之后直接上线”）。

核心池（auto_trade_cycle 里写死的股票 8 个、币 8 个）之外，从候选名单里按交易所的合约信息和 24 小时成交额挑：
  - 合约信息（每张面值、下单张数单位、价格精度、最大杠杆、上线时间、状态、品类）直接用交易所的，不手写——面值写错，
    按风险算出的张数就错；
  - 候选要：交易所在交易（live）、USDT 本位线性合约、品类对（股票 3 / 币 1）、上线够久、最小下单量就是张数单位、
    价格不太小、最大杠杆不太低、24 小时成交额够；够格的按成交额从大到小补到每个市场 max_pool 个；
  - 结果存在 instruments_meta.json：合约信息只增不删（挑上过又被挑掉的标的留着信息，已有的仓照常防护，只是不开新仓）。
这里只有纯函数和文件读写，周期（auto_trade_cycle.refresh_universe）负责拉数据和用结果。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

CATEGORY = {"stocks": "3", "crypto": "1"}   # 交易所 instCategory：3 = 股票代币，1 = 币


def category_ok(m: dict, market: str) -> bool:
    """品类对不对：股票必须是 3（防止同名的币当成股票）；币是 1，交易所没给品类时也算（候选名单里本来就是币）。"""
    c = str((m or {}).get("category") or "")
    return c == "3" if market == "stocks" else c in ("1", "")


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def inst_of(symbol: str) -> str:
    return f"{str(symbol).upper()}-USDT-SWAP"


def parse_meta(rows) -> dict:
    """交易所合约列表（okx market instruments --instType SWAP）→ {instId: 合约信息}，只留 USDT 本位线性永续。"""
    out = {}
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        inst = str(r.get("instId") or "")
        if not inst.endswith("-USDT-SWAP"):
            continue
        if (r.get("settleCcy") or "USDT") != "USDT" or (r.get("ctType") or "linear") != "linear":
            continue
        ct, lot, tick = _f(r.get("ctVal")), _f(r.get("lotSz")), _f(r.get("tickSz"))
        if not ct or not lot or not tick or ct <= 0 or lot <= 0 or tick <= 0:
            continue
        lev = _f(r.get("lever"))
        out[inst] = {"ct_val": ct, "lot_sz": lot, "tick_sz": tick, "min_sz": _f(r.get("minSz")) or lot,
                     "max_lever": int(lev) if lev and lev >= 1 else None,
                     "state": str(r.get("state") or ""), "category": str(r.get("instCategory") or ""),
                     "list_ms": _f(r.get("listTime")) or 0.0}
    return out


def parse_tickers(rows) -> dict:
    """行情列表（okx market tickers SWAP）→ {instId: (24 小时成交额 USDT, 最新价)}。"""
    out = {}
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        inst, last, vc = str(r.get("instId") or ""), _f(r.get("last")), _f(r.get("volCcy24h"))
        if inst and last and last > 0:
            out[inst] = ((vc or 0.0) * last, last)
    return out


def reject_reason(m: dict, tick, market: str, p: dict, now_ms: float):
    """候选不够格的原因；够格返回 None。p：这个市场的门槛 {min_turnover, min_days, min_price, min_lever}。"""
    if m.get("state") != "live":
        return f"交易所状态 {m.get('state') or '?'}"
    if not category_ok(m, market):
        return f"品类 {m.get('category') or '?'} 不是{'股票' if market == 'stocks' else '币'}"
    if m.get("list_ms") and now_ms - m["list_ms"] < p["min_days"] * 86400_000:
        return f"上线不到 {p['min_days']} 天"
    if (m.get("min_sz") or 0) > m["lot_sz"] * (1 + 1e-9):
        return "最小下单量大于张数单位"
    if (m.get("max_lever") or 0) < p["min_lever"]:
        return f"最大杠杆 {m.get('max_lever')} 倍太低"
    if not tick:
        return "取不到行情"
    turnover, last = tick
    if last < p["min_price"]:
        return f"价格 {last} 太小"
    if turnover < p["min_turnover"]:
        return f"24 小时成交额 {turnover / 1e6:.1f}M 不够 {p['min_turnover'] / 1e6:g}M"
    return None


def build(meta_rows, ticker_rows, core: dict, extras: dict, params: dict, now_ms: float, old: dict | None = None):
    """算新的候选池缓存。core / extras：{"stocks": [代码...], "crypto": [...]}；params：{市场: {max_pool, min_turnover,
    min_days, min_price, min_lever}}。返回 (缓存, 说明)；交易所数据明显不对（合约太少）返回 (None, 原因)。
    缓存：{"ts_ms", "meta": {instId: 合约信息 + turnover/last}, "active": {市场: [代码...]}, "why": {代码: 没挑上的原因}}。"""
    meta, ticks = parse_meta(meta_rows), parse_tickers(ticker_rows)
    if len(meta) < 20 or len(ticks) < 20:
        return None, f"交易所返回的合约 {len(meta)} 个、行情 {len(ticks)} 个，太少，沿用上次的"
    keep = dict((old or {}).get("meta") or {})   # 只增不删
    active, why = {}, {}
    for market in ("stocks", "crypto"):
        p = params[market]
        chosen = []
        for sym in core[market]:   # 核心池：交易所明确说不在交易才停开新仓；信息照常更新
            inst = inst_of(sym)
            m = meta.get(inst)
            if m:
                keep[inst] = dict(m, turnover=(ticks.get(inst) or (0.0, None))[0], last=(ticks.get(inst) or (0.0, None))[1])
            if m and m.get("state") != "live":
                why[sym] = f"交易所状态 {m.get('state')}"
                continue
            chosen.append(sym)
        ok = []
        for sym in extras[market]:
            inst = inst_of(sym)
            if sym in core["stocks"] or sym in core["crypto"]:
                continue
            m = meta.get(inst)
            if not m:
                why[sym] = "交易所没有这个合约"
                continue
            if inst in keep and category_ok(m, market):
                keep[inst] = dict(m, turnover=(ticks.get(inst) or (0.0, None))[0], last=(ticks.get(inst) or (0.0, None))[1])
            r = reject_reason(m, ticks.get(inst), market, p, now_ms)
            if r:
                why[sym] = r
                continue
            ok.append((ticks[inst][0], sym))
        ok.sort(key=lambda x: -x[0])
        room = max(int(p["max_pool"]) - len(chosen), 0)
        for turnover, sym in ok[:room]:
            chosen.append(sym)
            inst = inst_of(sym)
            keep[inst] = dict(meta[inst], turnover=turnover, last=ticks[inst][1])
        for turnover, sym in ok[room:]:
            why[sym] = f"成交额 {turnover / 1e6:.1f}M 排在 {p['max_pool']} 个以外"
        active[market] = chosen
    return {"ts_ms": now_ms, "meta": keep, "active": active, "why": why}, ""


def pools(cache: dict, core_stocks: list, core_crypto: list, extras: dict, margins=(100.0, 50.0)):
    """按缓存得出 (股票池, 币池) 的新列表（不改传进来的）。核心池的面值 / 张数单位 / 价格精度 / 最大杠杆以交易所为准；
    候选里挑上过（缓存里有合约信息、品类对）的加在后面；每个条目带 active（这一轮能不能开新仓）。没有缓存时就是核心池。"""
    meta = (cache or {}).get("meta") or {}
    act = (cache or {}).get("active") or {}
    out = []
    taken = {s["symbol"] for s in list(core_stocks) + list(core_crypto)}   # 一个代码只进一个市场的池子
    for market, core in (("stocks", core_stocks), ("crypto", core_crypto)):
        has_active = isinstance(act.get(market), list)
        names = set(act.get(market) or [])
        lst = []
        for s in core:
            e = {k: v for k, v in s.items() if k not in ("active", "max_lever")}
            m = meta.get(e["inst"])
            if m:
                e.update(ct_val=m["ct_val"], lot_sz=m["lot_sz"], tick_sz=m["tick_sz"])
                if m.get("max_lever"):
                    e["max_lever"] = m["max_lever"]
            e["active"] = (e["symbol"] in names) if has_active else True
            lst.append(e)
        # 审查修正：名单里删掉的、缓存里有的（挑上过、可能还有仓）也留在池子里，只防护（排在名单后面）
        listed = list(extras[market])
        others = sorted(k[:-len("-USDT-SWAP")] for k, m in meta.items()
                        if k.endswith("-USDT-SWAP") and isinstance(m, dict) and category_ok(m, market))
        for sym in listed + [x for x in others if x not in listed]:
            m = meta.get(inst_of(sym))
            if sym in taken or not isinstance(m, dict) or not category_ok(m, market):
                continue
            e = {"symbol": sym, "inst": inst_of(sym), "long_margin": margins[0], "short_margin": margins[1],
                 "ct_val": m["ct_val"], "lot_sz": m["lot_sz"], "tick_sz": m["tick_sz"], "extra": True,
                 "active": sym in names and sym in listed}   # 名单里删掉的不再开新仓
            if m.get("max_lever"):
                e["max_lever"] = m["max_lever"]
            lst.append(e)
            taken.add(sym)
        out.append(lst)
    return out[0], out[1]


def load(path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save(path, cache: dict):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
