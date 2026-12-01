#!/usr/bin/env python3
"""导出历史 K 线供规则策略回测（2026-11-29 r2.5 新增）。在 VM 上跑一次即可，需要补数据时再跑。

用 OKX 公开行情接口（不需要密钥，走 VM 的出口代理；urllib 会自动用环境变量里的代理）：
  GET {base}/api/v5/market/history-candles?instId=..&bar=15m&after=<毫秒>&limit=100
按时间从新到旧翻页，直到覆盖 --days 天。标的取 auto_trade_cycle.py 的 POOL_STOCKS + POOL_CRYPTO
（解析源码里的字面量，不导入交易代码）。

输出：<out>/history_<UTC 日期>/<instId>_<bar>.jsonl.gz，按时间正序，每行一根已收盘 K 线
  [ts 毫秒, open, high, low, close, vol]；manifest.json 记每个文件的条数和起止时间（失败的记错误）。
加 --upload 时上传到数据仓库（与 export_data.py 相同的 contents 接口和保险库占位符）。

用法：
  .venv-pa/bin/python ops/export_history.py --days 180
  .venv-pa/bin/python ops/export_history.py --days 180 --upload \\
      --repo tx1ang0303-cloud/PA_MUSE_DATA --credential custom.github-data
本脚本只读公开行情，不碰账户，不打印任何密钥。
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = 100            # history-candles 每页最多 100 根
DEFAULT_BASE = "https://www.okx.com"


def pool_insts(repo: Path) -> list:
    """auto_trade_cycle.py 里 POOL_STOCKS + POOL_CRYPTO 的 instId（按源码顺序）。"""
    tree = ast.parse((Path(repo) / "auto_trade_cycle.py").read_text(encoding="utf-8"))
    insts = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("POOL_STOCKS", "POOL_CRYPTO"):
            insts.extend(s["inst"] for s in ast.literal_eval(node.value))
    return insts


def fetch_page(base: str, inst: str, bar: str, after_ms=None, opener=urllib.request.urlopen,
               retries: int = 3, sleep=time.sleep) -> list:
    params = {"instId": inst, "bar": bar, "limit": PAGE}
    if after_ms:
        params["after"] = str(int(after_ms))
    req = urllib.request.Request(f"{base}/api/v5/market/history-candles?{urllib.parse.urlencode(params)}",
                                 headers={"User-Agent": "okx-pa-history"})
    last = None
    for i in range(retries):
        try:
            with opener(req, timeout=30) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            if str(d.get("code")) == "0":
                return d.get("data") or []
            last = f"code={d.get('code')} msg={d.get('msg')}"
        except Exception as e:   # 网络错误、限频（HTTP 429）等：退避重试
            last = str(e)
        sleep(1.0 * (i + 1))
    raise RuntimeError(f"{inst} {bar} 拉取失败：{last}")


def fetch_history(base: str, inst: str, bar: str, days: float, now_ms: int,
                  opener=urllib.request.urlopen, sleep=time.sleep, pause: float = 0.15) -> list:
    """最近 days 天的已收盘 K 线，按时间正序：[[ts, o, h, l, c, vol], ...]。"""
    start_ms = now_ms - int(days * 86400_000)
    rows, after = {}, None
    while True:
        page = fetch_page(base, inst, bar, after, opener=opener, sleep=sleep)
        if not page:
            break
        for r in page:
            ts = int(r[0])
            if ts < start_ms or (len(r) > 8 and str(r[8]) == "0"):   # 窗口外 / 还没收盘
                continue
            rows[ts] = [ts] + [float(x) for x in r[1:6]]
        oldest = min(int(r[0]) for r in page)
        if oldest <= start_ms or len(page) < PAGE or (after is not None and oldest >= after):
            break
        after = oldest
        sleep(pause)   # 公开接口限频：每 2 秒 20 次
    return [rows[t] for t in sorted(rows)]


def export_history(repo, out_root, days: float = 180, bars=("15m", "1H"), base: str = DEFAULT_BASE,
                   now=None, insts=None, opener=urllib.request.urlopen, sleep=time.sleep, log=print) -> Path:
    now_s = time.time() if now is None else now
    now_ms = int(now_s * 1000)
    out = Path(out_root) / ("history_" + datetime.fromtimestamp(now_s, timezone.utc).strftime("%Y-%m-%d"))
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"exported_at": datetime.fromtimestamp(now_s, timezone.utc).isoformat(timespec="seconds"),
                "days": days, "bars": list(bars), "source": f"{base}/api/v5/market/history-candles",
                "row_format": "[ts_ms, open, high, low, close, vol]", "files": {}}
    for inst in insts or pool_insts(repo):
        for bar in bars:
            key = f"{inst}_{bar}"
            try:
                rows = fetch_history(base, inst, bar, days, now_ms, opener=opener, sleep=sleep)
            except RuntimeError as e:
                manifest["files"][key] = {"error": str(e)}
                log(f"{key}：{e}")
                continue
            with gzip.open(out / f"{key}.jsonl.gz", "wt", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            manifest["files"][key] = {"n": len(rows), "first": rows[0][0] if rows else None,
                                      "last": rows[-1][0] if rows else None}
            log(f"{key}：{len(rows)} 根")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出历史 K 线供回测（只读公开行情）")
    ap.add_argument("--base", default=str(ROOT), help="代码仓库目录（读标的池）")
    ap.add_argument("--out", default="/tmp/okx-history")
    ap.add_argument("--days", type=float, default=180)
    ap.add_argument("--bars", default="15m,1H")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo", default="tx1ang0303-cloud/PA_MUSE_DATA")
    ap.add_argument("--credential", default="custom.github-data")
    ap.add_argument("--insts", default="", help="只拉这些标的(逗号分隔,如 ZEC-USDT-SWAP,ENA-USDT-SWAP)；不给则用静态池 "
                                                "POOL_STOCKS+POOL_CRYPTO。export_history() 本就支持 insts，这里暴露成 CLI 以便回测动态筛进来的标的")
    args = ap.parse_args(argv)
    out = export_history(args.base, args.out, args.days, tuple(b for b in args.bars.split(",") if b),
                         base=args.base_url, insts=[s for s in args.insts.split(",") if s] or None)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    bad = [k for k, v in manifest["files"].items() if "error" in v]
    print(f"已导出：{out}（{len(manifest['files']) - len(bad)} 个文件成功，{len(bad)} 个失败）")
    if args.upload:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from export_data import upload_dir, vault_token  # noqa: E402
        n = upload_dir(out, args.repo, vault_token(args.credential))
        print(f"已上传 {n} 个文件到 {args.repo}/{out.name}/")
    return 1 if bad and len(bad) == len(manifest["files"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
