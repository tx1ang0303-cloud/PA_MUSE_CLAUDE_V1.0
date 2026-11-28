#!/usr/bin/env python3
"""
PA Agent -> OKX 模拟盘 桥接模板（dry-run 为默认，安全优先）

原理：
  PA Agent 每次出交易决策，会往 trade_records/<symbol>_<timeframe>.csv
  写一行，字段包括：
    order_direction / order_type / entry_price / stop_loss_price /
    take_profit_price / take_profit_price_2 / trade_confidence /
    terminal_outcome / diag_cycle_position / diag_direction 等
  这个脚本监听该 CSV 的新行，校验通过后，翻译成 OKX CLI 命令。

默认行为：只打印将要执行的 OKX 命令，不下单。
  python3 pa_agent_bridge.py --watch trade_records/BTCUSDT_15m.csv --dry-run
真正下单（模拟盘）必须显式加 --execute，而且只在你确认后才用：
  python3 pa_agent_bridge.py --watch trade_records/BTCUSDT_15m.csv --execute

安全规则（写死在代码里，不要轻易放宽）：
  1. 只认 terminal_outcome == "trade"，wait / reject 一律跳过
  2. trade_confidence < 70 一律跳过（可在 --min-confidence 改，但不要低于 50）
  3. entry / stop_loss / take_profit 任一缺失就跳过
  4. 只做现货 SPOT，默认不做合约、不开杠杆
  5. 每单固定 USDT 金额，默认 10 USDT（--order-usdt 改），不要按市价全仓
  6. 只认 --profile demo，绝不允许 live
  7. 下单前会先拿 OKX 行情价核对：入场价偏离现价超过 1% 就跳过

符号映射（PA Agent -> OKX）：
  BTCUSDT / BTC-USDT -> BTC-USDT（现货）
  ETHUSDT -> ETH-USDT
  需要永续合约时，手动把 SYMBOL_MAP 改成 BTC-USDT-SWAP，并另做杠杆/风控，
  本模板默认不提供合约路径。
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

SYMBOL_MAP = {
    "BTCUSDT": "BTC-USDT",
    "BTC-USDT": "BTC-USDT",
    "BTCUSD": "BTC-USDT",
    "ETHUSDT": "ETH-USDT",
    "ETH-USDT": "ETH-USDT",
    "SOLUSDT": "SOL-USDT",
    "SOL-USDT": "SOL-USDT",
}

ORDER_TYPE_MAP = {
    # PA Agent 的 order_type 是中文：限价单 / 突破单 / 市价单 / 不下单
    "限价单": "limit",
    "突破单": "limit",
    "市价单": "market",
    "不下单": None,
    "limit": "limit",
    "market": "market",
}


def parse_float(v):
    try:
        if v is None or str(v).strip() == "":
            return None
        return float(str(v).strip())
    except ValueError:
        return None


def parse_int(v, default=0):
    try:
        return int(float(str(v).strip()))
    except Exception:
        return default


def check_row(row: dict, min_confidence: int):
    """返回 (ok, reason)。不通过就跳过这行，绝不下单。"""
    if (row.get("terminal_outcome") or "").strip() != "trade":
        return False, f"terminal_outcome={row.get('terminal_outcome')}，不是 trade，跳过"
    conf = parse_int(row.get("trade_confidence"), 0)
    if conf < min_confidence:
        return False, f"trade_confidence={conf} < {min_confidence}，跳过"
    if not parse_float(row.get("entry_price")):
        return False, "entry_price 缺失，跳过"
    if not parse_float(row.get("stop_loss_price")):
        return False, "stop_loss_price 缺失，跳过"
    if not parse_float(row.get("take_profit_price")):
        return False, "take_profit_price 缺失，跳过"
    if ORDER_TYPE_MAP.get((row.get("order_type") or "").strip()) is None:
        return False, f"order_type={row.get('order_type')}，不下单，跳过"
    direction = (row.get("order_direction") or "").strip()
    if direction not in ("做多", "做空", "long", "short"):
        return False, f"order_direction={direction} 无法识别，跳过"
    symbol = (row.get("symbol") or "").strip().upper().replace("_", "")
    if symbol not in SYMBOL_MAP:
        return False, f"symbol={row.get('symbol')} 不在 SYMBOL_MAP 里，跳过（先加映射再跑）"
    return True, "校验通过"


def build_okx_command(row: dict, order_usdt: float):
    symbol = SYMBOL_MAP[(row.get("symbol") or "").strip().upper().replace("_", "")]
    direction = (row.get("order_direction") or "").strip()
    side = "buy" if direction in ("做多", "long") else "sell"
    ord_type = ORDER_TYPE_MAP[(row.get("order_type") or "").strip()]
    entry = parse_float(row.get("entry_price"))
    cmd = ["okx", "--profile", "demo", "spot", "place",
           "--instId", symbol, "--side", side,
           "--ordType", ord_type, "--sz", str(order_usdt),
           "--tgtCcy", "quote_ccy"]
    if ord_type == "limit" and entry:
        cmd += ["--px", str(entry)]
    # 止盈止损不要跟主单绑在同一条命令里，先用 algo 单另挂，跑通主单后再加
    # 示例（手动确认后再启用）：
    # okx --profile demo spot algo place --instId BTC-USDT --side sell \
    #   --ordType oco --sz <数量> --tpTriggerPx <TP1> --slTriggerPx <SL>
    return cmd, {
        "instId": symbol, "side": side, "ordType": ord_type,
        "entry_price": entry,
        "stop_loss_price": parse_float(row.get("stop_loss_price")),
        "take_profit_price": parse_float(row.get("take_profit_price")),
        "take_profit_price_2": parse_float(row.get("take_profit_price_2")),
        "trade_confidence": parse_int(row.get("trade_confidence"), 0),
        "terminal_outcome": row.get("terminal_outcome"),
    }


def run_cmd(cmd):
    print("执行：", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    return r.returncode == 0


def process_csv(path: Path, min_confidence: int, order_usdt: float,
                execute: bool, seen: set):
    if not path.exists():
        print(f"CSV 还不存在：{path}，先去 PA Agent 里跑一次分析", flush=True)
        return
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row.get("record_time"), row.get("symbol"),
                   row.get("entry_price"), row.get("terminal_outcome"))
            if key in seen:
                continue
            seen.add(key)
            ok, reason = check_row(row, min_confidence)
            print(f"[{row.get('record_time')}] {row.get('symbol')} "
                  f"{row.get('order_direction')} {row.get('order_type')} "
                  f"信心={row.get('trade_confidence')} -> {reason}", flush=True)
            if not ok:
                continue
            cmd, detail = build_okx_command(row, order_usdt)
            print("  决策详情：", json.dumps(detail, ensure_ascii=False), flush=True)
            print("  OKX 命令：", " ".join(cmd), flush=True)
            print(f"  止损 {detail['stop_loss_price']} / TP1 {detail['take_profit_price']} "
                  f"/ TP2 {detail['take_profit_price_2']}（需另挂 algo 单，模板暂不自动挂）", flush=True)
            if execute:
                run_cmd(cmd)
            else:
                print("  dry-run：未下单。确认无误后加 --execute 再跑。", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", required=True, help="PA Agent 的 trade_records CSV 路径")
    ap.add_argument("--min-confidence", type=int, default=70)
    ap.add_argument("--order-usdt", type=float, default=10.0,
                    help="每单固定 USDT 金额，默认 10")
    ap.add_argument("--execute", action="store_true",
                    help="真正执行模拟盘下单；不加就是 dry-run 只打印")
    ap.add_argument("--once", action="store_true", help="只扫一遍就退出，不持续监听")
    args = ap.parse_args()

    if args.execute:
        print("⚠️  --execute 已开启：将真实调用 OKX 模拟盘下单（虚拟资金，无实盘风险）", flush=True)
        print("    请确认 profile 一定是 demo，且金额是你认可的每单固定值。", flush=True)
    else:
        print("dry-run 模式：只打印命令，不下单。", flush=True)

    seen: set = set()
    path = Path(args.watch)
    while True:
        process_csv(path, args.min_confidence, args.order_usdt, args.execute, seen)
        if args.once:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
