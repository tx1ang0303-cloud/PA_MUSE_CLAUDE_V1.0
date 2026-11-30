#!/usr/bin/env python3
"""数据分析（2026-11-29 r2.3 新增）：合并数据仓库 PA_MUSE_DATA 里的全部每日导出，按配置版本统计，
输出中文 Markdown 报告和 JSON 指标。Claude 的定时审查（ops/REVIEW_PLAYBOOK.md）用它出数字，
保证每次审查口径一致；改不改、怎么改由审查规程和用户决定，本脚本只统计、不下结论。

只读、不联网、只用标准库（VM 和本地 Pyodide 都能跑）。

用法：
  python ops/analyze_data.py --data <PA_MUSE_DATA 目录> [--repo <代码仓库目录>]
      [--out-md report.md] [--out-json metrics.json] [--now <epoch>]

口径：
  版本归属：决策按记录文件的 epoch（r2.3 起导出）、平仓按开仓时间，对照 deploy_history.jsonl 的部署时间
    归到版本；r2.3 之前的导出没有这些时间戳，归为「r2.3前（混合）」。执行记录、影子单自带 config_version。
    周期日志按行序（日志是追加写的）用「配置版本 X」行切分；r2 之前的代码没有这一行，记为「r2前」。
  费率：手续费 ÷ 开仓名义价值（开仓均价 × 张数 × 合约面值），即一进一出的往返费率。
  R：只有能和执行记录（trade_journal）对上的平仓才算（需要计划止损）。
  影子单回放：用 5m K 线，限价单在 STALE_MINUTES 内触及入场价算成交；之后先到止损（同一根 K 线两者都到
    也算止损，保守）还是先到 TP1（整单按 TP1 算，不模拟半仓和保本）；TIME_STOP_HOURS 内都没到按收盘价平。
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

EXPORT_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}$")
LEGACY = "r2.3前（混合）"
PRE_R2 = "r2前"
BJ = timezone(timedelta(hours=8))
# 合约面值（与 auto_trade_cycle.POOL 一致；给了 --repo 时以仓库里的 POOL 为准）。股票/ETF 永续都是 1。
DEFAULT_CT_VAL = {"BTC": 0.01, "ETH": 0.1, "SOL": 1.0, "XRP": 100.0, "DOGE": 1000.0, "BNB": 0.01,
                  "LINK": 1.0, "AVAX": 1.0}
DEFAULT_CONSTANTS = {
    "CONFIG_VERSION": None, "ROUND_TRIP_COST_PCT": 0.001, "MIN_STOP_DISTANCE_PCT": 0.003,
    "COST_WIN_PCT": None, "COST_LOSS_PCT": None,
    "MIN_CONFIDENCE": 60, "TIER2_MIN_CONFIDENCE": 50, "PA_SKIP_ATR_PCT": 0.0015,
    "STALE_MINUTES": 120, "TIME_STOP_HOURS": 8, "US_CALENDAR_LAST_DATE": None,
}
SLIPPAGE_ALLOWANCE = 0.0002   # 成本校准时在实测手续费上加的滑点余量（止损是市价成交）
EXPORT_STALE_HOURS = 30       # 最新导出超过这么久算数据中断

# 周期日志的下单漏斗（按出现次数统计；文字来自 auto_trade_cycle.py 的 log() 调用）
FUNNEL = [
    ("决策 trade", r"PA 决策：outcome=trade"),
    ("决策 wait", r"PA 决策：outcome=wait"),
    ("决策 reject", r"PA 决策：outcome=reject"),
    ("PA 失败/超时", r"PA 分析失败|读决策文件失败"),
    ("预筛：波动太小", r"结构止损难以达到最小止损距离"),
    ("预筛：连亏暂停", r"暂停开新仓"),
    ("计划风险低于下限", r"低于下限"),
    ("信心不在 Tier 区间", r"计划信心 \S+ 不在"),
    ("趋势否决", r"趋势确认否决"),
    ("预期/条件不满足", r"不满足："),
    ("已有同向挂单/仓位", r"已有同向挂单|不加仓"),
    ("额度或余额不足", r"将超|不足 \S+，跳过"),
    ("有反向仓不开对冲", r"对冲已关闭"),
    ("桥接校验未通过", r"桥接校验未通过"),
    ("执行桥接", r"执行桥接。"),
    ("影子单记录", r"Tier 2b 影子模式"),
    ("下单成功", r"placed: .*\(OK\)"),
    ("限价未成交撤单", r"秒内未成交"),
    ("止盈挂单挂上", r"止盈限价挂单已挂上"),          # r2.4：桥接输出（周期日志里的“桥接执行输出”）
    ("止盈退回条件单", r"止盈退回条件单"),
    ("熔断", r"周期结束（熔断"),
    ("信号关闭只防护", r"信号来源已关闭"),
    ("规则登记突破单", r"登记待触发突破单"),
    ("规则突破单触发", r"突破单已触发"),
    ("规则不追/撤销", r"重算盈亏比|重算扣成本期望|倍风险，不追|撤销未触发的突破单"),
    ("规则运行失败", r"\[规则\] (\S+ )?(运行失败|读结果失败|运行异常|执行异常)"),
    ("股票收盘前平仓", r"收盘前平仓：\S+ 仓"),
    ("股票收盘前不开新仓", r"收盘前 1 小时不开新仓"),
    ("区间挂单", r"\[区间\] 已挂"),                       # r3.0 股票区间系统
    ("区间成交", r"\[区间\] \S单成交"),
    ("区间反手", r"\[区间\] 反手"),
    ("区间收尾平仓", r"\[区间\] 收尾平仓"),
    ("区间不做（非区间系统的仓/单、冷却）", r"不做区间|多半是真突破打了止损），先停"),
    ("区间运行失败", r"\[区间\] \S*?(运行失败|读结果失败|运行异常|管理异常|登记异常|挂单异常|撤单异常)"),
    ("休市时段顺势仓收尾", r"休市时段顺势仓收尾：\S+ 仓"),         # r3.2
    ("分段止损补段", r"补上分段止损"),
    ("保本 / 锁利移动", r"(保本|锁利)移动："),
    ("周线参考减仓", r"周线参考——"),
    ("同一相关组不加", r"同一相关组的 \S+ 已经在做"),
    ("okx CLI 重装", r"okx CLI 缺失"),
    ("异常", r"Traceback|异常："),
]
_FUNNEL_RE = [(name, re.compile(p)) for name, p in FUNNEL]
CYCLE_RE = re.compile(r"^\S+ \S+ === 周期开始 ===(?: 配置版本 (\S+))?")
ATR_IN_RE = re.compile(r"^\S+ \S+ \[(\S+)\] 15m 波动 ([\d.]+)%，进入本轮 PA")
ATR_SKIP_RE = re.compile(r"^\S+ \S+ \[(\S+)\] 15m 波动 ([\d.]+)% 低于")
DECISION_RE = re.compile(r"^\S+ \S+ \[(\S+)\] PA 决策：outcome=(\S+) .*信心=(-?[\d.]+)")
CONF_BUCKETS = [("0", 0, 0), ("1–29", 1, 29), ("30–39", 30, 39), ("40–49", 40, 49),
                ("50–59", 50, 59), ("60–69", 60, 69), ("70–80", 70, 80), (">80", 81, 10 ** 9)]
ATR_BUCKETS = [(0.0, 0.0015), (0.0015, 0.0020), (0.0020, 0.0025), (0.0025, 0.0030),
               (0.0030, 0.0040), (0.0040, 1.0)]


# ── 小工具 ────────────────────────────────────────────────────────────────────

def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None   # NaN -> None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list:
    if not path.is_file():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def tag_to_config(tag):
    """v2026.11.29-r2.3 -> 2026-11-29-r2.3（版本号与 CONFIG_VERSION 的约定）；对不上原样返回。"""
    m = re.fullmatch(r"v(\d{4})\.(\d{2})\.(\d{2})-(r\d+(?:\.\d+)*)", tag or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}-{m.group(4)}" if m else (tag or None)


def short_version(v):
    m = re.search(r"-(r\d+(?:\.\d+)*)$", v or "")
    return m.group(1) if m else (v or "?")


def bj(epoch) -> str:
    e = _f(epoch)
    return datetime.fromtimestamp(e, BJ).strftime("%m-%d %H:%M") if e is not None else "?"


def summary(values) -> dict:
    vals = sorted(v for v in (_f(x) for x in values) if v is not None)
    if not vals:
        return {"n": 0}
    n = len(vals)

    def q(p):
        return vals[min(n - 1, int(round(p * (n - 1))))]
    return {"n": n, "mean": round(statistics.fmean(vals), 4),
            "sd": round(statistics.pstdev(vals), 4) if n > 1 else 0.0,
            "min": vals[0], "p25": q(0.25), "p50": q(0.5), "p75": q(0.75), "max": vals[-1]}


def pct(x, digits=1):
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def num(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


# ── 读取仓库常量（不导入交易代码，只解析源码里的字面量）─────────────────────────────

def module_literals(path: Path) -> dict:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Name):
                try:
                    out[t.id] = ast.literal_eval(value)
                except Exception:   # 表达式、函数调用等非字面量
                    pass
    return out


def read_repo(repo) -> dict:
    consts = dict(DEFAULT_CONSTANTS)
    ct_val = dict(DEFAULT_CT_VAL)
    target = None
    if repo:
        repo = Path(repo)
        sources = [module_literals(repo / "auto_trade_cycle.py"),
                   module_literals(repo / "PA_Agent" / "pa_agent" / "util" / "trade_metrics.py"),
                   module_literals(repo / "trade_guard.py")]
        for k in consts:
            for src in sources:
                if k in src:
                    consts[k] = src[k]
        cyc = sources[0]
        for s in list(cyc.get("POOL_STOCKS") or []) + list(cyc.get("POOL_CRYPTO") or []):
            if isinstance(s, dict) and s.get("symbol") and _f(s.get("ct_val")):
                ct_val[s["symbol"]] = float(s["ct_val"])
        target = _read_json(repo / "ops" / "deploy_target.json")
    # r2.4 之前没有分盈亏两侧的成本：两侧都按 ROUND_TRIP_COST_PCT
    consts["COST_WIN_PCT"] = consts.get("COST_WIN_PCT") or consts["ROUND_TRIP_COST_PCT"]
    consts["COST_LOSS_PCT"] = consts.get("COST_LOSS_PCT") or consts["ROUND_TRIP_COST_PCT"]
    return {"constants": consts, "ct_val": ct_val, "deploy_target": target}


# ── 读取与合并导出 ────────────────────────────────────────────────────────────

def load_export(d: Path) -> dict:
    log = []
    lp = d / "auto_trade.log.gz"
    if lp.is_file():
        with gzip.open(lp, "rt", encoding="utf-8", errors="replace") as f:
            log = [line.rstrip("\n") for line in f]
    candles = {}
    cdir = d / "candles"
    if cdir.is_dir():
        for p in sorted(cdir.glob("*_5m.json")):
            data = _read_json(p)
            rows = data if isinstance(data, list) else ((data or {}).get("data") or [])
            candles[p.name[:-len("_5m.json")]] = rows
    positions = _read_json(d / "positions_history.json")
    return {"name": d.name, "manifest": _read_json(d / "manifest.json") or {},
            "decisions": _read_jsonl(d / "decisions.jsonl.gz"),
            "journal": _read_jsonl(d / "trade_journal.jsonl"),
            "shadow": _read_jsonl(d / "tier2b_shadow.jsonl"),
            "rules": _read_jsonl(d / "rules_shadow.jsonl"),
            "deploys": _read_jsonl(d / "deploy_history.jsonl"),
            "positions": positions if isinstance(positions, list) else [],
            "log": log, "candles": candles}


def load_all(data_root) -> list:
    root = Path(data_root)
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and EXPORT_DIR_RE.match(p.name))
    return [load_export(d) for d in dirs]


def new_log_lines(prev: list, cur: list) -> list:
    """cur 里接在 prev 后面的新行。每次导出取的是日志末尾若干行，相邻两次会重叠；
    用 prev 最后 5 行在 cur 里定位，找不到（日志被截断或轮转）就整段算新的。"""
    if not prev:
        return list(cur)
    anchor = prev[-5:]
    k = len(anchor)
    for i in range(len(cur) - k, -1, -1):
        if cur[i:i + k] == anchor:
            return cur[i + k:]
    return list(cur)


def merge(exports: list) -> dict:
    data = {"exports": [], "decisions": [], "journal": [], "shadow": [], "rules": [], "positions": [],
            "deploys": [], "candles": {}, "log": []}
    seen = defaultdict(set)
    prev_log = None
    for e in exports:
        m = e["manifest"]
        data["exports"].append({
            "name": e["name"], "counts": m.get("counts") or {},
            **{k: m.get(k) for k in ("exported_at", "exported_at_epoch", "utc_offset_hours",
                                     "config_version", "code_commit", "deployed_tag")}})
        for r in e["decisions"]:
            key = (r.get("file"), r.get("ts"))
            if key not in seen["decisions"]:
                seen["decisions"].add(key)
                data["decisions"].append(dict(r, _export=e["name"],
                                              _export_version=m.get("config_version")))
        for name in ("journal", "shadow", "rules", "deploys"):
            for r in e[name]:
                key = json.dumps(r, sort_keys=True, ensure_ascii=False)
                if key not in seen[name]:
                    seen[name].add(key)
                    data[name].append(r)
        for r in e["positions"]:
            if not isinstance(r, dict):
                continue
            key = (r.get("instId"), r.get("posSide"), r.get("direction"), r.get("cTime"), r.get("uTime"))
            if key not in seen["positions"]:
                seen["positions"].add(key)
                data["positions"].append(r)
        for inst, rows in e["candles"].items():
            bucket = data["candles"].setdefault(inst, {})
            for row in rows:
                if isinstance(row, (list, tuple)) and len(row) >= 5:
                    vals = [_f(x) for x in row[:5]]
                    if None not in vals:
                        bucket[int(vals[0])] = (int(vals[0]), *vals[1:5])
        data["log"].extend(new_log_lines(prev_log, e["log"]))
        if e["log"]:
            prev_log = e["log"]
    data["candles"] = {k: [v[t] for t in sorted(v)] for k, v in data["candles"].items()}
    data["deploys"].sort(key=lambda r: _f(r.get("epoch")) or 0)
    data["positions"].sort(key=lambda r: _f(r.get("cTime")) or 0)
    return data


# ── 版本归属 ──────────────────────────────────────────────────────────────────

def deploy_timeline(deploys: list):
    """[(epoch, 配置版本)]：部署成功的时间点；以及第一次部署之前的版本（第一条记录的 from）。"""
    points, before = [], None
    for r in deploys:
        e = _f(r.get("epoch"))
        if e is None:
            continue
        if before is None and r.get("from"):
            before = tag_to_config(r["from"])
        if r.get("result") == "ok" and r.get("to"):
            points.append((e, tag_to_config(r["to"])))
    return points, before


def version_at(epoch, timeline, before, fallback):
    e = _f(epoch)
    if e is None:
        return fallback
    v = None
    for t, ver in timeline:
        if t <= e:
            v = ver
        else:
            break
    if v:
        return v
    if timeline and before:
        return before
    return fallback


def attribute_versions(data: dict) -> dict:
    timeline, before = deploy_timeline(data["deploys"])
    epochs = [_f(d.get("epoch")) for d in data["decisions"] if _f(d.get("epoch")) is not None]
    era_start = min(epochs) if epochs else None   # 有 epoch 的数据从这里开始（r2.3 起）
    for d in data["decisions"]:
        if _f(d.get("epoch")) is None:
            d["_version"] = LEGACY
        else:
            d["_version"] = version_at(d["epoch"], timeline, before, d.get("_export_version") or LEGACY)
    latest_manifest = next((x.get("config_version") for x in reversed(data["exports"])
                            if x.get("config_version")), None)
    for p in data["positions"]:
        ct = _f(p.get("cTime"))
        ct = ct / 1000 if ct is not None else None
        if ct is None or era_start is None or ct < era_start:
            p["_version"] = LEGACY
        else:
            p["_version"] = version_at(ct, timeline, before, latest_manifest or LEGACY)
    current = timeline[-1][1] if timeline else latest_manifest
    return {"timeline": timeline, "before_first_deploy": before, "current": current,
            "era_start": era_start}


def split_log_by_version(lines: list) -> dict:
    out = defaultdict(list)
    cur = PRE_R2
    for line in lines:
        m = CYCLE_RE.match(line)
        if m:
            cur = m.group(1) or PRE_R2
        out[cur].append(line)
    return out


def ordered_versions(*groups) -> list:
    seen = []
    for g in groups:
        for v in g:
            if v not in seen:
                seen.append(v)
    rank = {LEGACY: -2, PRE_R2: -1}
    return sorted(seen, key=lambda v: (rank.get(v, 0), v or ""))


# ── 统计 ──────────────────────────────────────────────────────────────────────

def log_funnel(lines: list) -> dict:
    c = Counter()
    for line in lines:
        if CYCLE_RE.match(line):
            c["周期数"] += 1
            continue
        for name, rx in _FUNNEL_RE:
            if rx.search(line):
                c[name] += 1
    c["PA 决策合计"] = c["决策 trade"] + c["决策 wait"] + c["决策 reject"]
    return dict(c)


def atr_outcomes(lines: list) -> dict:
    """进入 PA 时的 15m 波动（r2.3 起日志有）与本轮决策配对，按波动分桶。"""
    last_atr = {}
    buckets = {f"{lo:.2%}–{hi:.2%}" if hi < 1 else f"≥{lo:.2%}": Counter() for lo, hi in ATR_BUCKETS}

    def key(a):
        for lo, hi in ATR_BUCKETS:
            if lo <= a < hi:
                return f"{lo:.2%}–{hi:.2%}" if hi < 1 else f"≥{lo:.2%}"
        return None
    for line in lines:
        m = ATR_IN_RE.match(line)
        if m:
            last_atr[m.group(1)] = float(m.group(2)) / 100
            continue
        m = ATR_SKIP_RE.match(line)
        if m:
            k = key(float(m.group(2)) / 100)
            if k:
                buckets[k]["预筛跳过"] += 1
            continue
        m = DECISION_RE.match(line)
        if m and m.group(1) in last_atr:
            k = key(last_atr.pop(m.group(1)))
            if k:
                buckets[k]["PA"] += 1
                buckets[k][m.group(2)] += 1
    return {k: dict(v) for k, v in buckets.items() if v}


def classify_adjustment(a: dict) -> str:
    reason = str(a.get("reason") or "")
    if "stop distance" in reason:
        return "止损距离小于最小值"
    if "trader equation" in reason:
        return "交易者方程（扣成本后）不通过" if "round-trip cost" in reason else "交易者方程不通过"
    if "below minimum" in reason or "risk_reward" in reason:
        return "盈亏比低于下限"
    if "must form a valid" in reason:
        return "入场/止损/目标价位关系无效"
    if "already at/" in reason:
        return "K1 已触及止损，计划失效"
    text = re.sub(r"-?\d+(?:\.\d+)?", "N", reason)[:50]
    return f"{a.get('check') or '其他'}：{text}"


def decision_stats(rows: list) -> dict:
    out = {"n": len(rows), "outcomes": dict(Counter(str(r.get("outcome")) for r in rows)),
           "symbols": dict(Counter(str(r.get("symbol")) for r in rows)),
           "timeframes": dict(Counter(str(r.get("timeframe")) for r in rows)),
           "exceptions": sum(1 for r in rows if r.get("exception"))}
    conf = {}
    for oc in ("trade", "wait", "reject"):
        conf[oc] = summary(r.get("trade_confidence") for r in rows if r.get("outcome") == oc)
    out["confidence"] = conf
    nonzero = [_f(r.get("trade_confidence")) for r in rows]
    nonzero = [v for v in nonzero if v]
    out["confidence_nonzero"] = summary(nonzero)
    hist = Counter()
    for r in rows:
        v = _f(r.get("trade_confidence"))
        if v is None:
            continue
        for name, lo, hi in CONF_BUCKETS:
            if lo <= v <= hi:
                hist[name] += 1
                break
    out["confidence_hist"] = {name: hist.get(name, 0) for name, _, _ in CONF_BUCKETS}
    out["wait_ge60"] = sum(1 for r in rows if r.get("outcome") == "wait"
                           and (_f(r.get("trade_confidence")) or 0) >= 60)
    out["trade_lt50"] = sum(1 for r in rows if r.get("outcome") == "trade"
                            and (_f(r.get("trade_confidence")) or 0) < 50)
    reasons = Counter()
    model_reject = 0
    stop_dist = []
    for r in rows:
        adj = r.get("adjustments") or []
        for a in adj:
            if isinstance(a, dict):
                reasons[classify_adjustment(a)] += 1
                m = re.search(r"stop distance ([\d.]+)% of entry", str(a.get("reason") or ""))
                if m:
                    stop_dist.append(float(m.group(1)) / 100)
        if r.get("outcome") == "reject" and not adj:
            model_reject += 1
    if model_reject:
        reasons["模型自己判 reject（方程/门控，程序未改）"] += model_reject
    out["reject_reasons"] = dict(reasons.most_common())
    out["rejected_stop_distance"] = summary(stop_dist)
    plans = []
    for r in rows:
        e, s, t = _f(r.get("entry")), _f(r.get("stop")), _f(r.get("tp1"))
        if r.get("outcome") == "trade" and e and s and e != s:
            plans.append({"stop_pct": abs(e - s) / e, "rr": abs(t - e) / abs(e - s) if t else None})
    out["trade_plans"] = {"n": len(plans), "stop_pct": summary(p["stop_pct"] for p in plans),
                          "rr_tp1": summary(p["rr"] for p in plans if p["rr"] is not None)}
    usage = [r.get("usage") or {} for r in rows]
    out["tokens"] = {k: summary(u.get(k) for u in usage)
                     for k in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens", "total_tokens")}
    out["tokens_total"] = int(sum(_f(u.get("total_tokens")) or 0 for u in usage))
    sym = {}
    for s in sorted(out["symbols"]):
        rs = [r for r in rows if str(r.get("symbol")) == s]
        sym[s] = {"n": len(rs), "trade": sum(1 for r in rs if r.get("outcome") == "trade"),
                  "reject": sum(1 for r in rs if r.get("outcome") == "reject"),
                  "conf_mean": summary(r.get("trade_confidence") for r in rs).get("mean")}
    out["by_symbol"] = sym
    return out


def position_metrics(p: dict, ct_val: dict, candles: dict, journal_row=None) -> dict:
    inst = p.get("instId") or ""
    sym = inst.split("-")[0]
    side = p.get("direction") or p.get("posSide")
    sign = 1 if side == "long" else -1
    entry, close = _f(p.get("openAvgPx")), _f(p.get("closeAvgPx"))
    qty = _f(p.get("closeTotalPos")) or _f(p.get("openMaxPos"))
    pnl, fee = _f(p.get("pnl")) or 0.0, _f(p.get("fee")) or 0.0
    funding, realized = _f(p.get("fundingFee")) or 0.0, _f(p.get("realizedPnl")) or 0.0
    liq = _f(p.get("liqPenalty")) or 0.0   # 强平罚金（已含在 realizedPnl 里）
    ct, ut = _f(p.get("cTime")), _f(p.get("uTime"))
    m = {"inst": inst, "symbol": sym, "side": side, "version": p.get("_version"),
         "open": ct / 1000 if ct else None, "close": ut / 1000 if ut else None,
         "pnl": pnl, "fee": fee, "funding": funding, "realized": realized, "liq": liq,
         "lever": _f(p.get("lever")), "notional": None, "fee_rate": None,
         "hold_min": (ut - ct) / 60000 if ct and ut else None}
    notional = None
    if entry and qty and sym in ct_val:
        notional = entry * qty * ct_val[sym]
        est = (close - entry) * sign * qty * ct_val[sym] if close else None
        if est is not None and abs(pnl) > 0.05 and abs(est - pnl) > 0.05 * abs(pnl) + 0.01:
            notional = None   # 合约面值对不上，改用保证金法
    if notional is None:
        ratio, lev = _f(p.get("pnlRatio")), _f(p.get("lever"))
        if ratio and lev and abs(realized) > 1e-6:
            notional = abs(realized / ratio) * lev
    if notional:
        m["notional"] = notional
        m["fee_rate"] = -fee / notional
    bars = [b for b in candles.get(inst, []) if ct and ut and ct <= b[0] < ut]
    if entry and close:
        m["final_pct"] = (close - entry) * sign / entry
    if entry and bars:
        hi, lo = max(b[2] for b in bars), min(b[3] for b in bars)
        m["mfe_pct"] = ((hi - entry) if sign > 0 else (entry - lo)) / entry
        m["mae_pct"] = ((entry - lo) if sign > 0 else (hi - entry)) / entry
    if journal_row and notional:
        je, js = _f(journal_row.get("entry")), _f(journal_row.get("stop"))
        if je and js and je != js:
            risk_pct = abs(je - js) / je
            risk_amt = risk_pct * notional
            m.update({"tier": journal_row.get("tier"), "plan_conf": journal_row.get("confidence"),
                      "risk_pct": risk_pct, "net_r": realized / risk_amt, "gross_r": pnl / risk_amt,
                      "cost_r": -fee / risk_amt,
                      "journal_version": journal_row.get("config_version")})
            if m.get("mfe_pct") is not None:
                m["mfe_r"] = m["mfe_pct"] / risk_pct
    return m


def _group(items: list, key: str) -> dict:
    out = defaultdict(list)
    for x in items:
        out[x.get(key)].append(x)
    return dict(out)


def link_journal(positions: list, journal: list, stale_minutes: float) -> dict:
    """平仓记录对上执行记录：同标的、同方向，开仓时间在下单前 5 分钟到下单后 STALE_MINUTES+10 分钟之间，
    取时间最近的一条（执行记录在桥接返回后才写，成交可能略早于记录时间）。"""
    rows = [j for j in journal if _f(j.get("epoch")) is not None]
    out = {}
    for i, p in enumerate(positions):
        ct = _f(p.get("cTime"))
        if ct is None:
            continue
        ct /= 1000
        side = p.get("direction") or p.get("posSide")
        best = None
        for j in rows:
            e = _f(j["epoch"])
            window = 72 * 3600 if j.get("entry_mode") == "range" else (stale_minutes + 10) * 60   # r3.1
            if j.get("entry_mode") == "range":   # 区间单是只做挂单，成交价就是挂单价：对不上的（比如手动单）不算
                je, op = _f(j.get("entry")), _f(p.get("openAvgPx"))
                if not je or not op or abs(op - je) > je * 0.001:
                    continue
            if j.get("inst") == p.get("instId") and j.get("side") == side \
                    and e - 300 <= ct <= e + window:
                if best is None or e > _f(best["epoch"]):
                    best = j
        if best is not None:
            out[i] = best
    return out


def position_stats(items: list) -> dict:
    if not items:
        return {"n": 0}
    gross = sum(m["pnl"] for m in items)
    abs_gross = sum(abs(m["pnl"]) for m in items)
    fee = sum(m["fee"] for m in items)
    out = {"n": len(items), "wins": sum(1 for m in items if m["realized"] > 0),
           "gross": round(gross, 4), "fee": round(fee, 4),
           "funding": round(sum(m["funding"] for m in items), 4),
           "realized": round(sum(m["realized"] for m in items), 4),
           "fee_share_of_abs_gross": round(-fee / abs_gross, 4) if abs_gross else None,
           "fee_rate": summary(m["fee_rate"] for m in items if m["fee_rate"] is not None),
           "hold_min": summary(m["hold_min"] for m in items if m["hold_min"] is not None)}
    out["win_rate"] = round(out["wins"] / out["n"], 4)
    covered = [m for m in items if m.get("mfe_pct") is not None]
    out["mfe_covered"] = len(covered)
    out["giveback_pct"] = sum(1 for m in covered if m["mfe_pct"] >= 0.003 and m["realized"] <= 0)
    # 浮盈保住了多少：最终毛波幅 ÷ 最大浮盈（只看最大浮盈 ≥0.3% 的单；1 = 全保住，<0 = 由盈转亏）
    big = [m for m in covered if m["mfe_pct"] >= 0.003 and m.get("final_pct") is not None]
    out["capture"] = summary(m["final_pct"] / m["mfe_pct"] for m in big)
    rates = [m["fee_rate"] for m in items if m["fee_rate"] is not None]
    out["fee_rate_maker_share"] = (round(sum(1 for r in rates if r < 0.00085) / len(rates), 4)
                                   if rates else None)
    # r2.4 起止盈是挂单：挂单进、挂单出 ≈0.04%
    out["fee_rate_maker_maker_share"] = (round(sum(1 for r in rates if r < 0.00055) / len(rates), 4)
                                         if rates else None)
    linked = [m for m in items if m.get("net_r") is not None]
    out["linked"] = len(linked)
    if linked:
        out["net_r"] = summary(m["net_r"] for m in linked)
        out["cost_r"] = summary(m["cost_r"] for m in linked)
        out["giveback_1r"] = sum(1 for m in linked if (m.get("mfe_r") or 0) >= 1 and m["net_r"] <= 0)
        out["mfe_r_covered"] = sum(1 for m in linked if m.get("mfe_r") is not None)
        tiers = defaultdict(list)
        for m in linked:
            tiers[m.get("tier") or "?"].append(m)
        out["by_tier"] = {t: {"n": len(v), "wins": sum(1 for m in v if m["realized"] > 0),
                              "net_r_mean": round(statistics.fmean(m["net_r"] for m in v), 3),
                              "realized": round(sum(m["realized"] for m in v), 4)}
                          for t, v in sorted(tiers.items())}
    syms = defaultdict(list)
    for m in items:
        syms[m["symbol"]].append(m)
    out["by_symbol"] = {s: {"n": len(v), "wins": sum(1 for m in v if m["realized"] > 0),
                            "realized": round(sum(m["realized"] for m in v), 4),
                            "fee": round(sum(m["fee"] for m in v), 4)}
                        for s, v in sorted(syms.items())}
    return out


def replay_plan(plan: dict, start_ms: float, bars: list, cost_pct: float,
                fill_bars: int = 24, hold_bars: int = 96, cost_loss_pct: float | None = None) -> dict:
    """cost_pct 是盈利出场的往返成本，cost_loss_pct 是亏损出场的（不给就与 cost_pct 相同）。"""
    entry, stop, tp = (_f(plan.get(k)) for k in ("entry_price", "stop_loss_price", "take_profit_price"))
    is_long = plan.get("order_direction") in ("做多", "long")
    if None in (entry, stop, tp) or entry <= 0 or entry == stop:
        return {"result": "价格不全"}
    risk = abs(entry - stop)
    after = [b for b in bars if b[0] >= start_ms]
    fill = None
    for i, b in enumerate(after[:fill_bars]):
        if (b[3] <= entry) if is_long else (b[2] >= entry):
            fill = i
            break
    if fill is None:
        return {"result": "未成交" if len(after) >= fill_bars else "数据不足"}
    cost_r = entry * cost_pct / risk
    loss_r = entry * (cost_pct if cost_loss_pct is None else cost_loss_pct) / risk
    seg = after[fill:fill + hold_bars]
    for j, b in enumerate(seg):
        if (b[3] <= stop) if is_long else (b[2] >= stop):
            return {"result": "止损", "r": round(-1 - loss_r, 3)}
        if j > 0 and ((b[2] >= tp) if is_long else (b[3] <= tp)):   # 成交那根不算止盈（先后不明）
            return {"result": "止盈", "r": round(abs(tp - entry) / risk - cost_r, 3)}
    if len(seg) < hold_bars:
        return {"result": "数据不足"}
    last = seg[-1][4]
    move = (last - entry) if is_long else (entry - last)
    return {"result": "到时平仓", "r": round(move / risk - loss_r, 3)}


def replay_stop_entry(plan: dict, start_ms: float, bars: list, cost_win_pct: float, cost_loss_pct: float,
                      fill_bars: int = 6, hold_bars: int = 96) -> dict:
    """回放突破单（r2.6 规则引擎）：fill_bars 根 5m K 线内价格突破入场价才成交（跳空越过按开盘价成交），
    之后先到止损（同一根两边都到也算止损）还是先到 TP1（成交那根不算止盈）；hold_bars 内都没到按收盘价平。"""
    entry, stop, tp = (_f(plan.get(k)) for k in ("entry_price", "stop_loss_price", "take_profit_price"))
    is_long = plan.get("order_direction") in ("做多", "long")
    if None in (entry, stop, tp) or entry <= 0 or entry == stop:
        return {"result": "价格不全"}
    after = [b for b in bars if b[0] >= start_ms]
    fill, px = None, None
    for i, b in enumerate(after[:fill_bars]):
        if is_long and b[2] >= entry:
            fill, px = i, max(entry, b[1])
            break
        if not is_long and b[3] <= entry:
            fill, px = i, min(entry, b[1])
            break
    if fill is None:
        return {"result": "未触发" if len(after) >= fill_bars else "数据不足"}
    risk = abs(entry - stop)
    seg = after[fill:fill + hold_bars]
    slip = (px - entry) if is_long else (entry - px)       # 跳空多付的部分（R 里扣掉）
    for j, b in enumerate(seg):
        if (b[3] <= stop) if is_long else (b[2] >= stop):
            return {"result": "止损", "r": round(-1 - slip / risk - entry * cost_loss_pct / risk, 3)}
        if j > 0 and ((b[2] >= tp) if is_long else (b[3] <= tp)):
            return {"result": "止盈", "r": round(abs(tp - entry) / risk - slip / risk - entry * cost_win_pct / risk, 3)}
    if len(seg) < hold_bars:
        return {"result": "数据不足"}
    last = seg[-1][4]
    move = (last - px) if is_long else (px - last)
    return {"result": "到时平仓", "r": round(move / risk - entry * cost_loss_pct / risk, 3)}


def range_stats(rows: list) -> dict:
    """区间系统的记录（r3.0，system=stocks_range）：结论分布、不做的主要原因、给出过的区间个数。
    区间单是限价挂单，不能按突破单回放；实盘表现看执行记录对上的平仓（Tier「股-区间」，见 T10）。"""
    outcomes = Counter(str(r.get("outcome")) for r in rows)
    reasons = Counter(re.sub(r"-?\d+(?:\.\d+)?", "N", str(r.get("reason") or ""))[:60]
                      for r in rows if r.get("outcome") in ("wait", "reject"))
    ranges = {(r.get("inst"), (r.get("range") or {}).get("high"), (r.get("range") or {}).get("low"))
              for r in rows if r.get("outcome") == "trade"}
    return {"n": len(rows), "outcomes": dict(outcomes), "top_reasons": dict(reasons.most_common(6)),
            "ranges": len(ranges)}


def rules_stats(rows: list, candles: dict, consts: dict) -> dict:
    """规则引擎影子记录（r2.6）：结论分布、不做的原因、本来会下的单按突破单回放。
    r3.0 起区间系统的记录（system=stocks_range）不在这里算，见 range_stats。"""
    rows = [r for r in rows if r.get("system") not in ("stocks_range", "crypto_range")]
    extra = 0.0003   # 突破单入场是吃单：两侧成本各加 0.03%（与 brooks_rules 一致）
    cw = (consts.get("COST_WIN_PCT") or 0.001) + extra
    cl = (consts.get("COST_LOSS_PCT") or 0.001) + extra
    outcomes = Counter(str(r.get("outcome")) for r in rows)
    reasons = Counter(re.sub(r"-?\d+(?:\.\d+)?", "N", str(r.get("reason") or ""))[:60]
                      for r in rows if r.get("outcome") in ("wait", "reject"))
    res, rs, seen = Counter(), [], set()
    by_setup = defaultdict(list)
    for r in rows:
        plan = r.get("plan") or {}
        if r.get("outcome") != "trade" or _f(r.get("epoch")) is None:
            continue
        key = (r.get("inst"), plan.get("entry_price"), plan.get("stop_loss_price"))
        if key in seen:      # 同一个计划连续几轮都给出，只算一次
            continue
        seen.add(key)
        # 有效期与实盘一致（r2.7）：币的确认单（1H 信号棒）两小时 = 24 根 5m，其余 30 分钟 = 6 根
        # r3.2：休市时段的股票 1H 系统（stocks1h）确认单也是两小时
        fill = 24 if (plan.get("tier") or "确认") == "确认" and (r.get("market") == "crypto"
                                                              or r.get("system") == "stocks1h") else 6
        out = replay_stop_entry(plan, _f(r["epoch"]) * 1000, candles.get(r.get("inst"), []), cw, cl,
                                fill_bars=fill)
        res[out["result"]] += 1
        if "r" in out:
            rs.append(out["r"])
            by_setup[str(r.get("setup"))].append(out["r"])
    return {"n": len(rows), "outcomes": dict(outcomes), "top_reasons": dict(reasons.most_common(6)),
            "plans": len(seen), "replay": dict(res), "net_r": summary(rs),
            "wins": sum(1 for x in rs if x > 0),
            "by_setup": {k: {"n": len(v), "mean_r": round(statistics.fmean(v), 3)} for k, v in sorted(by_setup.items())}}


def shadow_stats(shadow: list, candles: dict, consts: dict) -> dict:
    fill_bars = int((consts.get("STALE_MINUTES") or 120) / 5)
    hold_bars = int((consts.get("TIME_STOP_HOURS") or 8) * 12)
    res = Counter()
    rs = []
    for row in shadow:
        e = _f(row.get("epoch"))
        if e is None:
            res["无时间戳（r2.3 前）"] += 1
            continue
        out = replay_plan(row.get("plan") or {}, e * 1000, candles.get(row.get("inst"), []),
                          consts.get("COST_WIN_PCT") or 0.001, fill_bars, hold_bars,
                          cost_loss_pct=consts.get("COST_LOSS_PCT") or 0.001)
        res[out["result"]] += 1
        if "r" in out:
            rs.append(out["r"])
    return {"n": len(shadow), "results": dict(res), "net_r": summary(rs),
            "wins": sum(1 for r in rs if r > 0)}


# ── 触发器（审查规程据此判断；这里只给事实，不做决定）──────────────────────────────

def triggers(m: dict, consts: dict, cur: str) -> list:
    out = []

    def add(tid, name, status, detail, needs_approval=True):
        out.append({"id": tid, "name": name, "status": status, "detail": detail,
                    "needs_approval": needs_approval})

    health = m["health"]
    issues = []
    if health.get("latest_age_hours") is not None and health["latest_age_hours"] > EXPORT_STALE_HOURS:
        issues.append(f"最新导出已 {health['latest_age_hours']:.0f} 小时")
    if health.get("deploy_failures"):
        issues.append(f"有 {health['deploy_failures']} 次部署失败/被拒")
    if health.get("target_mismatch"):
        issues.append(health["target_mismatch"])
    if health.get("calendar_warning"):
        issues.append(health["calendar_warning"])
    rule_fail = (m["funnel_by_version"].get(cur) or {}).get("规则运行失败", 0)
    if rule_fail >= 3:
        issues.append(f"规则引擎运行失败 {rule_fail} 次（当前版本）")
    add("T0", "数据与部署健康", "命中" if issues else "正常", "；".join(issues) or "无异常", False)

    all_pos = m["positions_all"]
    # 成本校准（r2.4 起分盈亏两侧）：只用当前版本的平仓——不同版本的出场方式不同
    # （r2.4 前止盈也是市价单），混在一起会把成本算高。
    cur_items = [x for x in m.get("positions", []) if x.get("version") == cur and x.get("fee_rate") is not None]
    cw, cl = consts.get("COST_WIN_PCT") or 0.001, consts.get("COST_LOSS_PCT") or 0.001
    wins = sorted(x["fee_rate"] for x in cur_items if x["realized"] > 0)
    losses = sorted(x["fee_rate"] for x in cur_items if x["realized"] <= 0)
    if len(cur_items) < 20:
        add("T1", "成本假设校准（COST_WIN_PCT / COST_LOSS_PCT）", "样本不足",
            f"当前版本有费率的平仓 {len(cur_items)} 笔（需 ≥20）；假设：盈利 {pct(cw, 3)}、亏损 {pct(cl, 3)}"
            + (f"；全部版本实测中位数 {pct((all_pos.get('fee_rate') or {}).get('p50'), 3)}"
               if (all_pos.get("fee_rate") or {}).get("n") else ""))
    else:
        notes, status = [], "未命中"
        for name, rates, assumed, slip in (("盈利", wins, cw, 0.0), ("亏损", losses, cl, SLIPPAGE_ALLOWANCE)):
            if len(rates) < 5:
                notes.append(f"{name}单 {len(rates)} 笔，样本不足")
                continue
            typical = rates[len(rates) // 2] + slip
            sug = min(0.0015, max(0.0003, round(typical, 4)))
            if assumed < typical - 0.0001:
                status, why = "命中", f"低估（建议上调到 {pct(sug, 3)}，收紧）"
            elif assumed > typical + 0.0003:
                status, why = "命中", f"高估（可下调到 {pct(sug, 3)}，属于放宽）"
            else:
                why = "相符"
            notes.append(f"{name}单 {len(rates)} 笔，实测中位数 {pct(rates[len(rates) // 2], 3)}"
                         + (f" + 滑点 {pct(slip, 2)}" if slip else "") + f"，假设 {pct(assumed, 3)}：{why}")
        add("T1", "成本假设校准（COST_WIN_PCT / COST_LOSS_PCT）", status, "；".join(notes))

    cur_pos = m["positions_by_version"].get(cur) or {"n": 0}
    tiers = cur_pos.get("by_tier") or {}
    t2a, t1 = tiers.get("Tier 2a") or {"n": 0}, tiers.get("Tier 1") or {"n": 0}
    detail = (f"当前版本 {short_version(cur)}：Tier 1 {t1['n']} 笔"
              + (f"（平均 {t1['net_r_mean']:+.2f}R）" if t1["n"] else "")
              + f"，Tier 2a {t2a['n']} 笔" + (f"（平均 {t2a['net_r_mean']:+.2f}R）" if t2a["n"] else ""))
    if max(t1["n"], t2a["n"]) < 20:
        add("T3", "信心门槛（只许收紧）", "样本不足", detail + "（单档需 ≥20 笔已对上执行记录的平仓）")
    else:
        hit = (t2a["n"] >= 20 and t2a["net_r_mean"] < -0.1) or (t1["n"] >= 20 and t1["net_r_mean"] < -0.2)
        add("T3", "信心门槛（只许收紧）", "命中" if hit else "未命中",
            detail + "；Tier 2a 平均 < −0.1R 或 Tier 1 < −0.2R 命中")

    fun = m["funnel_by_version"].get(cur) or {}
    runs = fun.get("PA 决策合计", 0) + fun.get("PA 失败/超时", 0)
    fail = fun.get("PA 失败/超时", 0)
    if runs < 20:
        add("T4", "新版本运行健康（回滚依据）", "样本不足", f"当前版本 PA 运行 {runs} 次（需 ≥20）", True)
    else:
        add("T4", "新版本运行健康（回滚依据）", "命中" if fail / runs >= 0.3 else "正常",
            f"PA 失败/超时 {fail}/{runs}（≥30% 命中）", True)

    ds = m["decisions_by_version"].get(cur) or {"n": 0}
    if ds.get("n", 0) < 150:
        add("T5", "信心标尺健康（提示词）", "样本不足", f"当前版本决策 {ds.get('n', 0)} 条（需 ≥150）")
    else:
        sd = (ds.get("confidence_nonzero") or {}).get("sd") or 0
        waits = (ds.get("outcomes") or {}).get("wait", 0)
        share = ds["wait_ge60"] / waits if waits else 0
        add("T5", "信心标尺健康（提示词）", "命中" if sd < 8 or share > 0.05 else "正常",
            f"非零信心标准差 {sd:.1f}（<8 命中），wait 里信心≥60 占 {share:.0%}（>5% 命中）")

    linked = all_pos.get("linked", 0)
    cov = all_pos.get("mfe_r_covered", 0)
    if cov < 10:
        add("T7", "浮盈回吐（r3 出场规则依据）", "样本不足",
            f"能算 R 且有 K 线的平仓 {cov} 笔（需 ≥10）；不按 R 的口径：曾浮盈 ≥0.3% 最终亏损 "
            f"{all_pos.get('giveback_pct', 0)}/{all_pos.get('mfe_covered', 0)} 笔")
    else:
        g = all_pos.get("giveback_1r", 0)
        add("T7", "浮盈回吐（r3 出场规则依据）", "命中" if g / cov >= 0.3 else "未命中",
            f"曾浮盈 ≥1R 最终净亏 {g}/{cov} 笔（≥30% 命中）")

    sh = m["shadow"]
    fills = sum(v for k, v in (sh.get("results") or {}).items() if k in ("止盈", "止损", "到时平仓"))
    if fills < 30:
        add("T8", "Tier 2b 影子单转实盘", "样本不足", f"可回放成交 {fills} 笔（需 ≥30）")
    else:
        mean_r = (sh.get("net_r") or {}).get("mean") or 0
        add("T8", "Tier 2b 影子单转实盘", "命中" if mean_r > 0.1 else "未命中",
            f"回放 {fills} 笔，平均净 {mean_r:+.2f}R（>0.1R 命中）")

    # T10（r2.6.1；r2.7 起币、股票分开算）规则单实盘止损线：按执行记录对上的平仓，Tier「币-*」「股-*」
    tiers = m["positions_all"].get("by_tier") or {}
    # r3.0：股票区间系统（Tier「股-区间」）单独算，不和股票顺势系统混在一起
    groups = (("币系统", lambda k: (k.startswith("币-") and k != "币-区间" and k != "币-试仓") or k == "规则"),
              ("股票系统", lambda k: k.startswith("股-") and k != "股-区间" and k != "股-试仓"),
              ("股票区间系统", lambda k: k == "股-区间"),
              ("股票休市系统", lambda k: k.startswith("股休-") and k != "股休-试仓"),   # r3.2：正股休市时段的股票顺势单
              ("试仓", lambda k: k.endswith("-试仓")),   # r3.5：试仓单单独算，攒够样本看赚亏
              ("币区间系统", lambda k: k == "币-区间"))   # r3.1
    for name, match in groups:
        parts = [v for k, v in tiers.items() if match(k)]
        n = sum(v["n"] for v in parts)
        realized = round(sum(v["realized"] for v in parts), 4)
        mean_r = (sum(v["net_r_mean"] * v["n"] for v in parts) / n) if n else 0.0
        if n < 20:
            add("T10", f"{name}规则单实盘表现（止损线）", "样本不足",
                f"已平仓 {n} 笔（需 ≥20）" + (f"，平均 {mean_r:+.2f}R、净 {realized:+.2f} USDT" if n else ""))
        else:
            bad = mean_r < -0.2 or realized < -30
            add("T10", f"{name}规则单实盘表现（止损线）", "命中" if bad else "正常",
                f"{n} 笔，平均 {mean_r:+.2f}R、净 {realized:+.2f} USDT"
                "（平均 < −0.2R 或净亏 > 30 USDT 命中：建议这套系统切回只防护）")
    ru = m.get("rules") or {}
    fills = sum(v for k, v in (ru.get("replay") or {}).items() if k in ("止盈", "止损", "到时平仓"))
    if fills < 30:
        add("T9", "规则引擎影子单转实盘", "样本不足",
            f"规则影子记录 {ru.get('n', 0)} 条、计划 {ru.get('plans', 0)} 个，可回放成交 {fills} 笔（需 ≥30）")
    else:
        mean_r = (ru.get("net_r") or {}).get("mean") or 0
        add("T9", "规则引擎影子单转实盘", "命中" if mean_r > 0.1 else "未命中",
            f"回放成交 {fills} 笔，平均净 {mean_r:+.2f}R（>0.1R 命中：可提议半仓上线）")
    atr = m.get("atr_by_bucket_current") or {}
    th = consts.get("PA_SKIP_ATR_PCT") or 0.0015
    near = None
    for k, v in atr.items():
        if k.startswith(f"{th:.2%}–"):
            near = v
    pa_near = (near or {}).get("PA", 0)
    if pa_near < 30:
        add("T2", "波动预筛门槛（PA_SKIP_ATR_PCT）", "样本不足",
            f"门槛 {pct(th, 2)}；刚过门槛那一档的 PA 运行 {pa_near} 次（需 ≥30，r2.3 起日志才有波动值）")
    else:
        trades = near.get("trade", 0)
        add("T2", "波动预筛门槛（PA_SKIP_ATR_PCT）", "命中" if trades == 0 else "未命中",
            f"刚过门槛那一档 PA {pa_near} 次、出 trade {trades} 次（0 次命中：可上调 0.05%，省 token）")
    return out


# ── 汇总与报告 ────────────────────────────────────────────────────────────────

def analyze(data_root, repo=None, now=None) -> dict:
    now = time.time() if now is None else now
    repo_info = read_repo(repo)
    consts, ct_val = repo_info["constants"], repo_info["ct_val"]
    data = merge(load_all(data_root))
    try:   # r3.8：候选池里的标的面值用导出的交易所合约信息（源码里只写了核心池的）
        for d in sorted(Path(data_root).iterdir()):
            meta = (_read_json(d / "state" / "instruments_meta.json") or {}).get("meta") or {}
            for inst, m in meta.items():
                if isinstance(m, dict) and _f(m.get("ct_val")):
                    ct_val[str(inst).split("-")[0]] = float(m["ct_val"])   # 以交易所为准（系统下单也用它）
    except Exception:
        pass
    ver = attribute_versions(data)
    cur = ver["current"]

    links = link_journal(data["positions"], data["journal"], consts.get("STALE_MINUTES") or 120)
    pos_items = [position_metrics(p, ct_val, data["candles"], links.get(i))
                 for i, p in enumerate(data["positions"])]
    # 统计口径修正（2026-11-30 自动审查）：用户也在同一个账户手动交易。r2.3 起系统每下一单都写执行记录，
    # 之后开的仓对不上执行记录的算手动单——单独列，不进按版本的统计和触发器（否则手动单的盈亏、手续费、强平
    # 会算成系统的：2026-11-30 那份导出里 r2.9 名下 13 笔全是手动的 SOXL，系统那段时间一单没下）
    j_epochs = [e for e in (_f(j.get("epoch")) for j in data["journal"]) if e is not None]
    first_j = min(j_epochs) if j_epochs else None
    for i, x in enumerate(pos_items):
        x["src"] = "system" if i in links else (
            "manual" if first_j is not None and (x.get("open") or 0) >= first_j else "unknown")
    manual_items = [x for x in pos_items if x["src"] == "manual"]
    pos_items = [x for x in pos_items if x["src"] != "manual"]
    manual = {"n": len(manual_items), "realized": round(sum(x["realized"] for x in manual_items), 4),
              "fee": round(sum(x["fee"] for x in manual_items), 4),
              "liq": round(sum(x["liq"] for x in manual_items), 4),
              "by_symbol": {s: {"n": len(v), "realized": round(sum(x["realized"] for x in v), 4)}
                            for s, v in sorted(_group(manual_items, "symbol").items())}}
    by_ver_pos = defaultdict(list)
    for m in pos_items:
        by_ver_pos[m["version"]].append(m)
    by_ver_dec = defaultdict(list)
    for d in data["decisions"]:
        by_ver_dec[d["_version"]].append(d)
    log_by_ver = split_log_by_version(data["log"])

    health = {"exports": len(data["exports"]), "latest": None, "latest_age_hours": None,
              "gaps": [], "deploys": data["deploys"][-10:], "deploy_failures": 0}
    ex_epochs = []
    for x in data["exports"]:
        e = _f(x.get("exported_at_epoch"))
        if e is None:
            try:   # 旧导出没有 epoch：文件夹名是 VM 本地时间，按 utc_offset_hours（缺省 0）换算
                off = _f(x.get("utc_offset_hours")) or 0.0
                e = (datetime.strptime(x["name"], "%Y-%m-%d_%H%M%S")
                     .replace(tzinfo=timezone(timedelta(hours=off))).timestamp())
            except ValueError:
                e = None
        ex_epochs.append(e)
    if data["exports"]:
        health["latest"] = data["exports"][-1]
        if ex_epochs[-1] is not None:
            health["latest_age_hours"] = round((now - ex_epochs[-1]) / 3600, 1)
        for a, b, x in zip(ex_epochs, ex_epochs[1:], data["exports"][1:]):
            if a is not None and b is not None and b - a > EXPORT_STALE_HOURS * 3600:
                health["gaps"].append(f"{x['name']} 前中断 {(b - a) / 3600:.0f} 小时")
    last_review_epoch = None
    health["deploy_failures"] = sum(1 for r in data["deploys"]
                                    if r.get("result") in ("failed", "rejected", "fetch_failed")
                                    and (last_review_epoch is None or (_f(r.get("epoch")) or 0) > last_review_epoch))
    target = (repo_info.get("deploy_target") or {}).get("tag")
    latest_cfg = (health["latest"] or {}).get("config_version")
    if target and latest_cfg and tag_to_config(target) != latest_cfg:
        health["target_mismatch"] = (f"部署目标 {target}，但最新导出的配置版本是 {latest_cfg}"
                                     "（Muse 还没部署，或部署失败）")
    last_day = consts.get("US_CALENDAR_LAST_DATE")
    if last_day:
        try:
            days_left = (datetime.strptime(last_day, "%Y-%m-%d").replace(tzinfo=BJ).timestamp() - now) / 86400
            if days_left < 45:
                health["calendar_warning"] = f"美股休市日表只到 {last_day}（还剩 {days_left:.0f} 天），需要补下一年"
        except ValueError:
            pass

    versions = ordered_versions(by_ver_dec, by_ver_pos, log_by_ver)
    cur_log = log_by_ver.get(cur, [])
    metrics = {
        "generated_at": datetime.fromtimestamp(now, BJ).isoformat(timespec="seconds"),
        "constants": consts, "current_version": cur, "versions": versions,
        "timeline": [{"epoch": e, "version": v, "bj": bj(e)} for e, v in ver["timeline"]],
        "health": health,
        "funnel_by_version": {v: log_funnel(log_by_ver[v]) for v in versions if v in log_by_ver},
        "decisions_by_version": {v: decision_stats(by_ver_dec[v]) for v in versions if v in by_ver_dec},
        "positions_by_version": {v: position_stats(by_ver_pos[v]) for v in versions if v in by_ver_pos},
        "positions_all": position_stats(pos_items),
        "positions": pos_items,
        "positions_manual": manual,   # 手动单（不进上面的统计和触发器）
        "journal": {"n": len(data["journal"]),
                    "by_version_tier": dict(Counter(f"{short_version(j.get('config_version'))} {j.get('tier')}"
                                                    for j in data["journal"])),
                    "bridge_failures": sum(1 for j in data["journal"] if (j.get("bridge_rc") or 0) != 0),
                    "linked_positions": len(links)},
        "shadow": shadow_stats(data["shadow"], data["candles"], consts),
        "rules": rules_stats(data["rules"], data["candles"], consts),
        "rules_range": range_stats([r for r in data["rules"] if r.get("system") == "stocks_range"]),
        "rules_range_crypto": range_stats([r for r in data["rules"] if r.get("system") == "crypto_range"]),
        "atr_by_bucket_current": atr_outcomes(cur_log),
    }
    metrics["triggers"] = triggers(metrics, consts, cur)
    return metrics


def _table(headers, rows) -> list:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def render(m: dict) -> str:
    c = m["constants"]
    h = m["health"]
    cur = m["current_version"]
    L = [f"# PA 系统数据分析（自动生成，{m['generated_at']} 北京时间）", "",
         f"数据：{h['exports']} 份导出；当前版本 {cur}；代码里的假设：往返成本 盈利 {pct(c['COST_WIN_PCT'], 2)} / "
         f"亏损 {pct(c['COST_LOSS_PCT'], 2)}、"
         f"最小止损 {pct(c['MIN_STOP_DISTANCE_PCT'], 2)}、全仓信心 ≥{c['MIN_CONFIDENCE']}、半仓 ≥{c['TIER2_MIN_CONFIDENCE']}、"
         f"波动预筛 {pct(c['PA_SKIP_ATR_PCT'], 2)}。", "",
         "## 1. 数据与部署健康", ""]
    lt = h.get("latest") or {}
    L.append(f"- 最新导出 {lt.get('name', '无')}（配置 {lt.get('config_version')}，代码 {lt.get('code_commit')}"
             + (f"，版本号 {lt.get('deployed_tag')}" if lt.get("deployed_tag") else "")
             + (f"），距今 {h['latest_age_hours']} 小时" if h.get("latest_age_hours") is not None else "）"))
    for g in h.get("gaps") or []:
        L.append(f"- 导出中断：{g}")
    if h.get("target_mismatch"):
        L.append(f"- ⚠ {h['target_mismatch']}")
    if h.get("calendar_warning"):
        L.append(f"- ⚠ {h['calendar_warning']}")
    if h.get("deploys"):
        L.append("- 最近部署：" + "；".join(
            f"{bj(r.get('epoch'))} {r.get('from') or '?'}→{r.get('to') or '?'} {r.get('result')}"
            for r in h["deploys"][-5:]))
    else:
        L.append("- 部署记录：暂无（r2.3 的自动部署上线后才有）")
    L += ["", "## 2. 下单漏斗（周期日志，按配置版本）", ""]
    cols = ["周期数", "决策 trade", "决策 wait", "决策 reject", "PA 失败/超时", "预筛：波动太小", "预筛：连亏暂停",
            "计划风险低于下限", "信心不在 Tier 区间", "趋势否决", "已有同向挂单/仓位", "额度或余额不足",
            "有反向仓不开对冲", "桥接校验未通过", "执行桥接", "下单成功", "限价未成交撤单", "止盈挂单挂上",
            "止盈退回条件单", "影子单记录", "熔断"]
    rows = []
    for v, f in m["funnel_by_version"].items():
        rows.append([short_version(v)] + [f.get(k, 0) for k in cols])
    L += _table(["版本"] + cols, rows) if rows else ["（无日志）"]
    L += ["", "## 3. 决策与信心（按版本）", ""]
    rows = []
    for v, d in m["decisions_by_version"].items():
        oc = d["outcomes"]
        nz = d["confidence_nonzero"]
        tok = d["tokens"]["total_tokens"]
        rows.append([short_version(v), d["n"], oc.get("trade", 0), oc.get("wait", 0), oc.get("reject", 0),
                     num(nz.get("mean"), 1), num(nz.get("sd"), 1), d["wait_ge60"], d["trade_lt50"],
                     f"{(tok.get('mean') or 0) / 1000:.0f}k", d["exceptions"]])
    L += _table(["版本", "决策", "trade", "wait", "reject", "非零信心均值", "标准差", "wait≥60", "trade<50",
                 "每次 token", "异常"], rows) if rows else ["（无决策）"]
    for v, d in m["decisions_by_version"].items():
        L += ["", f"**{short_version(v)} 信心分布**：" + "，".join(f"{k} {n}" for k, n in d["confidence_hist"].items()),
              f"**{short_version(v)} 否决原因**：" + ("，".join(f"{k} {n}" for k, n in d["reject_reasons"].items()) or "无")]
        tp = d["trade_plans"]
        if tp["n"]:
            L.append(f"**{short_version(v)} trade 计划**：{tp['n']} 个，止损距离中位数 {pct(tp['stop_pct'].get('p50'), 2)}，"
                     f"TP1 盈亏比中位数 {num(tp['rr_tp1'].get('p50'))}")
        sd = d["rejected_stop_distance"]
        if sd.get("n"):
            L.append(f"**{short_version(v)} 因止损太近被否**：{sd['n']} 个，止损距离中位数 {pct(sd['p50'], 2)}")
        L.append(f"**{short_version(v)} 按标的**：" + "，".join(
            f"{s} {x['n']} 次（trade {x['trade']}，reject {x['reject']}，信心均值 {num(x['conf_mean'], 0)}）"
            for s, x in d["by_symbol"].items()))
    L += ["", "## 4. 已平仓（系统单，按开仓时的版本；金额 USDT）", ""]
    mn = m.get("positions_manual") or {}
    if mn.get("n"):
        L.append(f"手动单（r2.3 起没对上系统执行记录的平仓）{mn['n']} 笔：净 {mn['realized']:+.2f}，手续费 {mn['fee']:.2f}"
                 + (f"，强平罚金 {mn['liq']:.2f}" if mn.get("liq") else "") + "；"
                 + "，".join(f"{s} {x['n']} 笔 {x['realized']:+.2f}" for s, x in mn["by_symbol"].items())
                 + "。不计入下表和触发器。")
        L.append("")
    rows = []
    for v, p in list(m["positions_by_version"].items()) + [("合计", m["positions_all"])]:
        if not p.get("n"):
            continue
        fr = p.get("fee_rate") or {}
        rows.append([short_version(v) if v != "合计" else "合计", p["n"], f"{p['win_rate']:.0%}", num(p["gross"]),
                     num(p["fee"]), num(p["funding"]), num(p["realized"]),
                     pct(p.get("fee_share_of_abs_gross"), 0), pct(fr.get("p50"), 3),
                     f"{p['linked']}" + (f"（平均 {p['net_r']['mean']:+.2f}R）" if p.get("net_r") else "")])
    L += _table(["版本", "笔数", "胜率", "毛盈亏", "手续费", "资金费", "净盈亏", "手续费/|毛盈亏|", "往返费率中位数",
                 "能算 R 的笔数"], rows) if rows else ["（无平仓）"]
    pa = m["positions_all"]
    if pa.get("n"):
        L.append("")
        L.append(f"- 按标的：" + "，".join(f"{s} {x['n']} 笔 净 {x['realized']:+.2f}（费 {x['fee']:.2f}）"
                                       for s, x in pa["by_symbol"].items()))
        cap = pa.get("capture") or {}
        if cap.get("n"):
            L.append(f"- 浮盈保住比例：最大浮盈 ≥0.3% 的 {cap['n']} 笔，最终毛波幅 ÷ 最大浮盈 中位数 {cap['p50']:.0%}"
                     f"（最低 {cap['min']:.0%}；1 = 全保住，负数 = 由盈转亏）")
        if pa.get("fee_rate_maker_share") is not None:
            mm = pa.get("fee_rate_maker_maker_share") or 0
            L.append(f"- 费率分档：挂单进出（≈0.04%，r2.4 起止盈挂单）占 {mm:.0%}，"
                     f"挂单进、吃单出（≈0.07%）占 {pa['fee_rate_maker_share'] - mm:.0%}，"
                     f"其余是吃单进出（≈0.10%）")
        L.append(f"- 浮盈回吐：曾浮盈 ≥0.3% 最终亏损 {pa['giveback_pct']}/{pa['mfe_covered']} 笔（有 K 线覆盖的）"
                 + (f"；曾浮盈 ≥1R 最终净亏 {pa['giveback_1r']}/{pa['mfe_r_covered']} 笔" if pa.get("linked") else ""))
        if pa.get("by_tier"):
            L.append("- 按 Tier：" + "，".join(f"{t} {x['n']} 笔 胜 {x['wins']} 平均 {x['net_r_mean']:+.2f}R 净 {x['realized']:+.2f}"
                                             for t, x in pa["by_tier"].items()))
    j = m["journal"]
    L += ["", f"## 5. 执行记录与影子单", "",
          f"- 执行记录 {j['n']} 条（" + ("，".join(f"{k} {n}" for k, n in j["by_version_tier"].items()) or "无")
          + f"），桥接失败 {j['bridge_failures']}，对上平仓 {j['linked_positions']} 笔"]
    sh = m["shadow"]
    L.append(f"- Tier 2b 影子单 {sh['n']} 条，回放：" + ("，".join(f"{k} {n}" for k, n in sh["results"].items()) or "无")
             + (f"；平均净 {sh['net_r']['mean']:+.2f}R" if sh["net_r"].get("n") else ""))
    ru = m.get("rules") or {}
    if ru.get("n"):
        L.append(f"- 规则引擎影子记录 {ru['n']} 条：" + "，".join(f"{k} {v}" for k, v in ru["outcomes"].items())
                 + f"；计划 {ru['plans']} 个，回放：" + ("，".join(f"{k} {v}" for k, v in ru["replay"].items()) or "无")
                 + (f"；平均净 {ru['net_r']['mean']:+.2f}R" if ru["net_r"].get("n") else ""))
        if ru.get("top_reasons"):
            L.append("- 规则不做的主要原因：" + "；".join(f"{k}（{v}）" for k, v in ru["top_reasons"].items()))
    for key, name in (("rules_range", "股票区间系统"), ("rules_range_crypto", "币区间系统")):   # r3.1
        rr = m.get(key) or {}
        if rr.get("n"):
            L.append(f"- {name}记录 {rr['n']} 条：" + "，".join(f"{k} {v}" for k, v in rr["outcomes"].items())
                     + f"；给出过 {rr['ranges']} 个区间")
            if rr.get("top_reasons"):
                L.append(f"- {name}不做的主要原因：" + "；".join(f"{k}（{v}）" for k, v in rr["top_reasons"].items()))
    if m.get("atr_by_bucket_current"):
        L.append("- 当前版本按 15m 波动分档：" + "；".join(
            f"{k}：PA {v.get('PA', 0)}（trade {v.get('trade', 0)}），预筛跳过 {v.get('预筛跳过', 0)}"
            for k, v in m["atr_by_bucket_current"].items()))
    L += ["", "## 6. 触发器（审查规程按这里判断）", ""]
    L += _table(["编号", "检查", "状态", "需要用户批准", "依据"],
                [[t["id"], t["name"], t["status"], "是" if t["needs_approval"] else "否（只报告）", t["detail"]]
                 for t in m["triggers"]])
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="合并 PA_MUSE_DATA 的导出并统计（只读）")
    ap.add_argument("--data", required=True)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    ap.add_argument("--now", type=float)
    args = ap.parse_args(argv)
    m = analyze(args.data, args.repo, args.now)
    text = render(m)
    if args.out_md:
        Path(args.out_md).write_text(text, encoding="utf-8")
    else:
        print(text)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str),
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
