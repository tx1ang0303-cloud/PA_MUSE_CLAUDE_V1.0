#!/usr/bin/env python3
"""导出运行数据，供本地分析（2026-11-29 r2.1 新增）。建议每天在 VM 上跑一次。

在 --out 目录下按导出时间建一个子目录，内容：
  decisions.jsonl.gz       最近 N 小时每一轮 PA 决策的摘要（不含 K 线和完整对话，体积小）
  trade_journal.jsonl      每次调用桥接下单的执行意图记录（去掉桥接原始输出）
  tier2b_shadow.jsonl      Tier 2b 影子单记录
  rules_shadow.jsonl       规则引擎影子记录（r2.6：每个 PA 轮次每个标的一行，含本来会下的单）
  rule_entry_events.jsonl  最近 N 小时的入场阶段和时间戳，只保留诊断字段
  trend_gate_summary.json  趋势门槛、数据缺失和只读替代方案评估计数
  range_mtf_summary.json   8 个股票合约和 8 个币的区间观察汇总，最多 24 小时，不导出原始秒线
  auto_trade.log.gz        周期日志最后 --log-lines 行（不按时间截：周期进程的时区在不同环境下不一致；
                           长串编号和可用余额已打码）
  positions_history.json   OKX 最近 100 条已平仓记录（只保留价格、方向、盈亏、手续费、时间等分析字段，
                           不含仓位号、账户号等编号）

  candles/<inst>_5m.json   涉及标的最近 300 根 5m K 线（回放影子单、算每笔单的最大浮盈/浮亏）
  deploy_history.jsonl     自动部署记录（ops/auto_deploy.sh 写，r2.3 新增；全部行，没有密钥）
  auto_deploy.log          自动部署输出最后 300 行（打码同周期日志）
  manifest.json            导出时间（含 epoch）、窗口、配置版本、代码版本与版本号、各文件条数
  state/                   r3.2 起：range_state.json（区间系统挂单 / 认领的成交）、rules_pending.json（待触发单）、
                           manual_busy.json（用户在手动操作的标的）、trade_state.json 里的 owned / mixed / plans / positions
                           （系统仓、混合仓、下单计划）；订单号一律打码

决策摘要里的 epoch 是记录文件的修改时间（r2.3 新增）：周期进程的时区不固定，分析时按 epoch 对照部署记录归版本。

脱敏：数据仓库可能公开，所以导出时一律去掉账户相关的编号和余额（见 sanitize_* 函数）。

用法：
  .venv-pa/bin/python ops/export_data.py --hours 24
  .venv-pa/bin/python ops/export_data.py --hours 24 --upload \
      --repo tx1ang0303-cloud/PA_MUSE_DATA --credential custom.github-data

上传走 GitHub REST API 的 contents 接口（Bearer 头）。Muse 的出口代理只替换 Bearer 头里的密钥占位符，
所以不用 git。凭据只需要对数据仓库有 Contents: Read and write 权限。
本脚本只读取运行文件，不改任何交易状态，不打印任何密钥。
"""
from __future__ import annotations

import argparse
import base64
import collections
import gzip
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAULT_BIN = "/opt/muse/skills/custom-connector-setup/bin"


# ── 决策记录摘要 ──────────────────────────────────────────────────────────────

def _raw_snippet(obj, key: str, width: int = 300):
    """从原始回复里粗略截取某个字段附近的文字（旧记录没有单独保存模型原话时用）。"""
    if not obj:
        return None
    raw = json.dumps(obj, ensure_ascii=False)
    i = raw.find(key)
    return raw[i:i + width] if i >= 0 else None


def summarize_record(rec: dict, name: str) -> dict:
    """把一条 PA 完整记录压缩成分析需要的字段。"""
    meta = rec.get("meta") or {}
    s1 = rec.get("stage1_diagnosis") or {}
    s2 = rec.get("stage2_decision") or {}
    d = s2.get("decision") or {}
    term = s2.get("terminal") or {}
    ncp = s2.get("next_cycle_prediction") or {}
    tc = s1.get("trend_context") or {}
    adjustments = [
        {"check": a.get("check"), "reason": str(a.get("reason", ""))[:300]}
        for a in (s2.get("decision_adjustments") or []) if isinstance(a, dict)
    ]
    model_conf = d.get("model_trade_confidence_reasoning_before_no_order")
    if not model_conf and adjustments:
        model_conf = _raw_snippet(rec.get("stage2_response"), "trade_confidence_reasoning")
    exc = rec.get("exception")
    return {
        "file": name,
        "ts": meta.get("timestamp_local_iso"),
        "symbol": meta.get("symbol"),
        "timeframe": meta.get("timeframe"),
        "stance": meta.get("decision_stance"),
        "cycle_position": s1.get("cycle_position"),
        "direction": s1.get("direction"),
        "primary_direction": tc.get("primary_direction"),
        "market_phase": s1.get("market_phase"),
        "transition_risk": s1.get("transition_risk"),
        "diagnosis_confidence": s1.get("diagnosis_confidence"),
        "gate_result": s1.get("gate_result"),
        "outcome": term.get("outcome"),
        "terminal_node": term.get("node_id"),
        "order_type": d.get("order_type"),
        "order_direction": d.get("order_direction"),
        "entry": d.get("entry_price"),
        "stop": d.get("stop_loss_price"),
        "tp1": d.get("take_profit_price"),
        "tp2": d.get("take_profit_price_2"),
        "trade_confidence": d.get("trade_confidence"),
        "trade_confidence_reasoning": d.get("trade_confidence_reasoning"),
        "model_trade_confidence_reasoning": model_conf,
        "estimated_win_rate": d.get("estimated_win_rate"),
        "adjustments": adjustments,
        "next_cycle_direction": ncp.get("direction"),
        "usage": rec.get("usage_total"),
        "exception": exc.get("category") if isinstance(exc, dict) else exc,
    }


def recent_record_files(base: Path, since_epoch: float) -> list[Path]:
    files = [p for p in base.glob("headless_out_*_live/records/pending/*.json")
             if p.is_file() and p.stat().st_mtime >= since_epoch]
    return sorted(files, key=lambda p: p.stat().st_mtime)


# ── 脱敏（2026-11-29 r2.1.1）：数据仓库可能公开，导出前去掉账户相关的编号和余额 ──────

# OKX 已平仓记录只保留分析需要的字段；posId、uid、tradeId 等编号一律不导出。
POSITION_FIELDS = (
    "instId", "instType", "posSide", "direction", "mgnMode", "lever", "ccy",
    "openAvgPx", "closeAvgPx", "openMaxPos", "closeTotalPos",
    "realizedPnl", "pnl", "pnlRatio", "fee", "fundingFee", "liqPenalty",
    "type", "cTime", "uTime",
)
# 执行意图记录里不导出桥接的原始输出（可能带订单号、账户信息）。
JOURNAL_DROP_FIELDS = ("bridge_tail",)

_LONG_ID_RE = re.compile(r"\d{10,}")
_BALANCE_RE = re.compile(r"(可用(?:\s*USDT)?\s*)-?\d+(?:\.\d+)?")


def sanitize_position_row(row):
    if not isinstance(row, dict):
        return row
    return {k: row[k] for k in POSITION_FIELDS if k in row}


def sanitize_journal_row(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in JOURNAL_DROP_FIELDS}


_ID_KEYS = {"ord_id", "algo_id", "ordId", "algoId", "clOrdId", "posId", "uid", "acctId"}


def _is_id_key(k) -> bool:
    """订单号 / 仓位号这类编号字段（r3.2 审查修正：按键名规则认，attachAlgoId、tradeId、billId 之类也打码；
    instId 是标的名，不打码）。"""
    k = str(k)
    return k in _ID_KEYS or (k.lower().endswith(("id", "_id")) and k.lower() not in ("instid", "inst_id"))


def sanitize_state(obj):
    """状态文件打码（r3.2）：订单号、仓位号这类编号字段换成 <id>，其余（价位、方向、时间、张数）原样保留。"""
    if isinstance(obj, dict):
        return {k: ("<id>" if _is_id_key(k) and v not in (None, "") else sanitize_state(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_state(v) for v in obj]
    if isinstance(obj, str):
        return _LONG_ID_RE.sub("<id>", obj)   # 字符串里夹着的长编号也打码
    return obj


def _export_state_files(base: Path, out: Path, counts: dict):
    """r3.x 的状态文件（打码后）放到 state/ 下，审查时能直接看区间系统、手动让开、系统仓的判断。"""
    (out / "state").mkdir(parents=True, exist_ok=True)
    for fname, keep in (("range_state.json", None), ("rules_pending.json", None), ("manual_busy.json", None),
                        ("instruments_meta.json", None),   # r3.8 候选池（交易所的公开合约信息）
                        ("trade_state.json", ("owned", "mixed", "plans", "positions"))):
        src = base / fname
        try:
            data = json.loads(src.read_text(encoding="utf-8")) if src.is_file() else {}
        except Exception:
            data = {}
        if keep and isinstance(data, dict):
            data = {k: data.get(k) for k in keep if k in data}
        (out / "state" / fname).write_text(json.dumps(sanitize_state(data), ensure_ascii=False, indent=1),
                                           encoding="utf-8")
        counts[f"state/{fname}"] = len(data) if isinstance(data, (dict, list)) else 0


def sanitize_log_line(line: str) -> str:
    """日志里的长串数字（订单号、算法单号、毫秒时间戳）和可用余额打码。"""
    line = _LONG_ID_RE.sub("<id>", line)
    return _BALANCE_RE.sub(r"\1<余额>", line)


# ── 其他运行文件 ──────────────────────────────────────────────────────────────

def tail_lines(path: Path, n: int) -> list[str]:
    """文件最后 n 行（内存只保留 n 行）。"""
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return list(collections.deque(f, maxlen=n))


def config_version(base: Path):
    try:
        text = (base / "auto_trade_cycle.py").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r'^CONFIG_VERSION = "([^"]+)"', text, re.M)
    return m.group(1) if m else None


def _git(base: Path, *args):
    try:
        r = subprocess.run(["git", *args], cwd=str(base), capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except Exception:
        return None


def git_head(base: Path):
    return _git(base, "rev-parse", "--short", "HEAD")


def git_tag(base: Path):
    """当前检出的版本号（HEAD 正好在某个 tag 上时）；不在 tag 上返回 None。"""
    return _git(base, "describe", "--tags", "--exact-match", "HEAD")


def okx_json(*args, base: Path = ROOT):
    """与周期脚本相同的 okx CLI 调用；失败返回 None。"""
    try:
        r = subprocess.run(["okx", "--profile", "live", "--json", *args], cwd=str(base),
                           capture_output=True, text=True, timeout=60)
        return json.loads(r.stdout)
    except Exception:
        return None


def _inst_of(symbol) -> str | None:
    if not symbol:
        return None
    s = str(symbol)
    return s if "-" in s else f"{s}-USDT-SWAP"


# ── 导出 ──────────────────────────────────────────────────────────────────────

def _export_range_summary(base, out, since, now, counts):
    counts["range_mtf_observed_symbols"] = counts["range_mtf_unreadable_symbols"] = None
    try:
        # Resolve modules from the code checkout when run as python ops/export_data.py.
        sys.path.insert(0, str(ROOT))
        try:
            from research.range_mtf_report import report
        finally:
            sys.path.pop(0)
        data = report(base / "range_mtf_research", since_ms=int(since*1000), now_ms=int(now*1000))
        payload = json.dumps(data, indent=1, allow_nan=False)
        states = collections.Counter(row["status"] for row in data["instruments"].values())
    except Exception:
        states = None
        payload = '{"mode":"research_only","status":"unavailable"}'
    try:
        (out / "range_mtf_summary.json").write_text(payload + "\n", encoding="utf-8")
    except OSError:
        return
    if states is not None:
        counts["range_mtf_observed_symbols"] = states["observed"]
        counts["range_mtf_unreadable_symbols"] = states["read_error"] + states["time_limit"]


_EVENT_LABELS = {
    "signal_key": r"[a-f0-9]{16}", "plan_key": r"[a-f0-9]{16}",
    "symbol": r"[A-Za-z][A-Za-z0-9_-]{0,31}", "system": r"[a-z][a-z0-9_]{0,31}",
    "stage": r"[a-z][a-z_0-9]{0,47}", "reason": r"[a-z][a-z_0-9]{0,47}",
    "route": r"trigger|market", "bar_period": r"[1-9][0-9]{0,2}[smhSMH]",
}
_EVENT_TIMES = ("bar_close_at", "decided_at", "submit_at", "reply_at", "trigger_at",
                "last_fill_at", "first_fill_at")


def _entry_event(row, since, now):
    if not isinstance(row, dict):
        return
    epoch = row.get("epoch")
    if type(epoch) not in (int, float) or not since <= epoch <= now:
        return
    result = {"epoch": epoch}
    for k, pattern in _EVENT_LABELS.items():
        v = row.get(k)
        result[k] = v if isinstance(v, str) and re.fullmatch(pattern, v) else None
    if not result["plan_key"] or not result["stage"]:
        return
    for k in _EVENT_TIMES:
        v = row.get(k)
        result[k] = v if type(v) in (int, float) and 0 < v < 1e10 else None
    if result["stage"] == "registered":
        for key in ("bar_to_decision_ms", "decision_to_registration_ms", "bar_to_registration_ms"):
            value = row.get(key)
            result[key] = value if type(value) is int and 0 <= value < 10**13 else None
    return result


def _export_entry_events(base, out, since, now, counts):
    name = "rule_entry_events.jsonl"
    counts[name] = None
    n = 0
    try:
        with (out / name).open("w", encoding="utf-8") as dst:
            if not (base / name).is_file():
                return
            with (base / name).open(encoding="utf-8", errors="replace") as src:
                for line in src:
                    try:
                        row = _entry_event(json.loads(line), since, now)
                    except (ValueError, RecursionError):
                        continue
                    if row:
                        dst.write(json.dumps(row, allow_nan=False) + "\n")
                        n += 1
        counts[name] = n
    except OSError:
        pass


def export(base: Path, out_root: Path, hours: float, log_lines: int = 40000,
           now: float | None = None, okx=okx_json) -> Path:
    now = time.time() if now is None else now
    since = now - hours * 3600
    out = out_root / datetime.fromtimestamp(now).strftime("%Y-%m-%d_%H%M%S")
    (out / "candles").mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    summaries = []
    for p in recent_record_files(base, since):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        s = summarize_record(rec, p.name)
        s["epoch"] = round(p.stat().st_mtime, 1)
        summaries.append(s)
    with gzip.open(out / "decisions.jsonl.gz", "wt", encoding="utf-8") as f:
        for s in summaries:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    counts["decisions"] = len(summaries)

    insts = {_inst_of(s.get("symbol")) for s in summaries}
    for fname in ("trade_journal.jsonl", "tier2b_shadow.jsonl", "rules_shadow.jsonl"):
        src = base / fname
        rows_out = []
        for line in (src.read_text(encoding="utf-8").splitlines() if src.is_file() else []):
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            insts.add(row.get("inst"))
            rows_out.append(json.dumps(sanitize_journal_row(row), ensure_ascii=False))
        (out / fname).write_text("\n".join(rows_out) + ("\n" if rows_out else ""), encoding="utf-8")
        counts[fname] = len(rows_out)
        if fname == "rules_shadow.jsonl":
            counts["trend_gate_evaluations"] = None
            try:
                sys.path.insert(0, str(ROOT))
                try:
                    from research.trend_gate_report import summarize
                finally:
                    sys.path.pop(0)
                diagnostic = summarize(rows_out, since, now)
                diagnostic["source_status"] = "ok" if src.is_file() else "missing"
                (out / "trend_gate_summary.json").write_text(
                    json.dumps(diagnostic, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
                if diagnostic["source_status"] == "ok":
                    counts["trend_gate_evaluations"] = diagnostic["totals"].get("evaluations", 0)
            except Exception:
                pass  # Distinguish missing summary by null count; do not abort the export.

    log = [sanitize_log_line(line) for line in tail_lines(base / "auto_trade.log", log_lines)]
    with gzip.open(out / "auto_trade.log.gz", "wt", encoding="utf-8") as f:
        f.writelines(log)
    counts["log_lines"] = len(log)
    _export_state_files(base, out, counts)   # r3.2

    # 自动部署记录与输出（r2.3）：审查据此核对 Muse 是否已部署目标版本、部署是否失败
    deploys = []
    src = base / "deploy_history.jsonl"
    for line in (src.read_text(encoding="utf-8").splitlines() if src.is_file() else []):
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            deploys.append(json.dumps(row, ensure_ascii=False))
    (out / "deploy_history.jsonl").write_text("\n".join(deploys) + ("\n" if deploys else ""),
                                              encoding="utf-8")
    counts["deploy_history.jsonl"] = len(deploys)
    dlog = [sanitize_log_line(line) for line in tail_lines(base / "auto_deploy.log", 300)]
    (out / "auto_deploy.log").write_text("".join(dlog), encoding="utf-8")
    counts["auto_deploy_log_lines"] = len(dlog)

    ph = okx("account", "positions-history", "--instType", "SWAP", "--limit", "100")
    rows = ph if isinstance(ph, list) else ((ph or {}).get("data") or [] if isinstance(ph, dict) else [])
    rows = [sanitize_position_row(r) for r in rows]
    (out / "positions_history.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    counts["positions_history"] = len(rows)
    for row in rows:
        if isinstance(row, dict):
            insts.add(row.get("instId"))

    n_candles = 0
    for inst in sorted(i for i in insts if i):
        data = okx("market", "candles", inst, "--bar", "5m", "--limit", "300")
        if data:
            (out / "candles" / f"{inst}_5m.json").write_text(json.dumps(data), encoding="utf-8")
            n_candles += 1
    counts["candle_files"] = n_candles
    _export_entry_events(base, out, since, now, counts)
    _export_range_summary(base, out, since, now, counts)

    local = datetime.fromtimestamp(now).astimezone()
    manifest = {
        "exported_at": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
        "exported_at_epoch": round(now, 1),
        "utc_offset_hours": round(local.utcoffset().total_seconds() / 3600, 2),
        "window_hours": hours,
        "config_version": config_version(base),
        "code_commit": git_head(base),
        "deployed_tag": git_tag(base),
        "counts": counts,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return out


# ── 上传到数据仓库（GitHub contents API，Bearer）────────────────────────────────

def github_get_sha(repo: str, path: str, token: str, opener=urllib.request.urlopen):
    """已存在文件的 blob sha（GitHub contents API 更新文件时必须带上，否则 422）；文件不存在(404)返回 None。
    r3.24.1（用户 2026-12-01 指出）：原来 PUT 不带 sha，往已存在路径重传（补传失败的那个文件、或重跑同一天目录）
    会被 GitHub 拒成 422。日常导出每次写新日期目录所以没撞上。"""
    url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}"
    req = urllib.request.Request(url, method="GET", headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "okx-pa-export",
    })
    try:
        with opener(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None   # 新文件：不带 sha 走创建
        raise
    return data.get("sha") if isinstance(data, dict) else None


def github_put_file(repo: str, path: str, content: bytes, token: str, message: str,
                    opener=urllib.request.urlopen, sha: str | None = None) -> int:
    url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}"
    payload = {"message": message, "content": base64.b64encode(content).decode("ascii")}
    if sha:
        payload["sha"] = sha   # r3.24.1：更新已存在文件必须带 sha，否则 422
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="PUT", headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "okx-pa-export",
    })
    with opener(req, timeout=120) as resp:
        return int(getattr(resp, "status", 0) or resp.getcode())


def upload_dir(export_dir: Path, repo: str, token: str, opener=urllib.request.urlopen) -> int:
    n = 0
    for p in sorted(x for x in export_dir.rglob("*") if x.is_file()):
        rel = p.relative_to(export_dir.parent).as_posix()   # 例：2026-11-30_060000/decisions.jsonl.gz
        sha = github_get_sha(repo, rel, token, opener=opener)   # r3.24.1：已存在则带 sha 更新，避免重传 422
        status = github_put_file(repo, rel, p.read_bytes(), token, f"数据导出 {rel}", opener=opener, sha=sha)
        if status not in (200, 201):
            raise RuntimeError(f"上传失败 {rel}: HTTP {status}")
        n += 1
    return n


def vault_token(credential: str) -> str:
    """与 run_pa_with_vault.py 相同的方式取保险库占位符（不是真 token，由出口代理替换）。"""
    sys.path.insert(0, VAULT_BIN)
    from dynamic_credentials import dynamic_credential_entry  # noqa: E402
    return dynamic_credential_entry(credential, "access_token")["surrogate"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出运行数据供本地分析（只读，不打印密钥）")
    ap.add_argument("--base", default=str(ROOT))
    ap.add_argument("--out", default="/tmp/okx-export")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--log-lines", type=int, default=40000)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo", default="tx1ang0303-cloud/PA_MUSE_DATA")
    ap.add_argument("--credential", default="custom.github-data")
    args = ap.parse_args(argv)

    out = export(Path(args.base), Path(args.out), args.hours, args.log_lines,
                 okx=lambda *a: okx_json(*a, base=Path(args.base)))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(f"已导出：{out}")
    print(json.dumps(manifest, ensure_ascii=False))
    if args.upload:
        n = upload_dir(out, args.repo, vault_token(args.credential))
        print(f"已上传 {n} 个文件到 {args.repo}/{out.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
