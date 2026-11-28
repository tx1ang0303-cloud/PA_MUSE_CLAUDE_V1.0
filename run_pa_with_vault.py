#!/usr/bin/env python3
"""Run pa_headless_run.py with the DeepSeek key from the vault surrogate.
Usage: run_pa_with_vault.py <SYMBOL> <OUT_DIR> [SOURCE] [STANCE] [TIMEFRAME]
  e.g. SOXL headless_out_soxl okx extreme_aggressive 5m
SOURCE 默认 okx（OKX 永续实时 K 线）；要回 yfinance 传 yfinance。
STANCE 默认 balanced；conservative 保守 / aggressive 激进 / extreme_aggressive 极度激进。
TIMEFRAME 默认 5m。
No real key is printed, logged, or written to disk.
"""
import os, sys
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry
entry = dynamic_credential_entry("custom.deepseek", "access_token")
os.environ["PA_LLM_API_KEY"] = entry["surrogate"]
os.environ["PA_LLM_MODEL"] = "deepseek-flash"
# 2026-11-29 审查：线上交易者方程按扣往返成本后校验（见 PA_Agent/pa_agent/util/trade_metrics.py
# 的 ROUND_TRIP_COST_PCT）。GUI 与原项目测试不设这个变量，仍是原来的毛方程。
os.environ["PA_EQUATION_INCLUDE_COSTS"] = "1"
symbol = sys.argv[1] if len(sys.argv) > 1 else "BTC-USD"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "headless_out"
source = sys.argv[3] if len(sys.argv) > 3 else "okx"
stance = sys.argv[4] if len(sys.argv) > 4 else "balanced"
timeframe = sys.argv[5] if len(sys.argv) > 5 else "5m"
sys.argv = ["pa_headless_run.py", "--symbol", symbol, "--timeframe", timeframe, "--bars", "100", "--out-dir", out_dir, "--source", source, "--stance", stance]
import importlib.util
spec = importlib.util.spec_from_file_location("pa_headless_run", "/home/hatch/workspace/okx-demo-setup/pa_headless_run.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
raise SystemExit(mod.main())
