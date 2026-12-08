"""2026-11-29 r2.5（用户定“直接去掉 LLM”）：信号来源关闭时只做防护；历史 K 线导出（打桩，不联网）。"""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import auto_trade_cycle as cycle

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_history", ROOT / "ops" / "export_history.py")
eh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eh)


# ── 信号来源关闭 ────────────────────────────────────────────────────────────

def test_signal_source_off_returns_before_any_pa():
    assert cycle.SIGNAL_SOURCE in ("off", "rules")   # r2.6 起为 "rules"
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    off = body.index('if SIGNAL_SOURCE == "off":')
    # 关闭分支在防护（裸仓检查）和熔断之后、在任何 PA 调用之前
    assert body.index("attach_missing_oco") < off
    assert body.index("breaker_status") < off   # r3.1：熔断分三种（breaker_status）
    for later in ("symbols_for_pa(", "rotate_crypto()", "run_pa_parallel(", "trade_one("):
        assert later not in body, later
    assert "本轮只做防护，不开新仓" in body[off:off + 400]


# ── 历史 K 线导出 ────────────────────────────────────────────────────────────

BAR = 15 * 60_000
NOW_MS = 1_796_000_000_000


class FakeOKX:
    """按 after 参数从新到旧返回分页；总共 250 根 15m K 线，最新一根未收盘。"""

    def __init__(self, n=250, fail_inst=None):
        self.series = [NOW_MS - BAR * i for i in range(n)]   # 新 → 旧
        self.calls, self.fail_inst = [], fail_inst

    def __call__(self, req, timeout=0):
        q = {k: v[0] for k, v in parse_qs(urlparse(req.full_url).query).items()}
        self.calls.append(q)
        if q["instId"] == self.fail_inst:
            raise OSError("HTTP 429")
        after = int(q["after"]) if "after" in q else None
        older = [t for t in self.series if after is None or t < after][:int(q["limit"])]
        data = [[str(t), "1", "2", "0.5", "1.5", "10", "0", "0", "0" if t == NOW_MS else "1"] for t in older]
        body = json.dumps({"code": "0", "msg": "", "data": data}).encode("utf-8")

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return body
        return Resp()


def test_pool_insts_from_repo():
    insts = eh.pool_insts(ROOT)
    assert len(insts) == 24 and insts[0] == "SOXL-USDT-SWAP" and "BTC-USDT-SWAP" in insts and "AAVE-USDT-SWAP" in insts


def test_fetch_history_paginates_back_to_window():
    fake = FakeOKX()
    days = 2.0   # 2 天 = 192 根 15m
    rows = eh.fetch_history("https://x", "BTC-USDT-SWAP", "15m", days, NOW_MS, opener=fake,
                            sleep=lambda s: None)
    start = NOW_MS - int(days * 86400_000)
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)          # 正序
    assert rows[0][0] >= start and rows[-1][0] == NOW_MS - BAR         # 窗口内；未收盘那根丢掉
    assert len(rows) == 192
    assert len(fake.calls) == 2 and "after" not in fake.calls[0]       # 第二页从第一页最旧那根往前翻
    assert rows[0][1:] == [1.0, 2.0, 0.5, 1.5, 10.0]


def test_export_history_writes_files_and_records_errors(tmp_path):
    fake = FakeOKX(fail_inst="ETH-USDT-SWAP")
    out = eh.export_history(ROOT, tmp_path, days=1, bars=("15m",), base="https://x", now=NOW_MS / 1000,
                            insts=["BTC-USDT-SWAP", "ETH-USDT-SWAP"], opener=fake, sleep=lambda s: None,
                            log=lambda m: None)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["files"]["BTC-USDT-SWAP_15m"]["n"] == 96                   # 窗口含两端共 97 根，去掉未收盘的 1 根
    assert "HTTP 429" in m["files"]["ETH-USDT-SWAP_15m"]["error"]       # 重试 3 次后记错误，不中断
    with gzip.open(out / "BTC-USDT-SWAP_15m.jsonl.gz", "rt", encoding="utf-8") as f:
        assert len(f.readlines()) == 96
    assert out.name.startswith("history_")
