#!/usr/bin/env python3
"""PA Agent 无头运行器（headless, no GUI, no orders）.

目标：不用 pa_agent/main.py（PyQt6 GUI），直接走决策层：
    yfinance BTC-USD 15m K 线
      -> pa_agent.data.snapshot.build_analysis_frame (100 根已收盘 K 线)
      -> pa_agent.ai.prompt_assembler.PromptAssembler 组装 Stage 1 Prompt
      -> （有 LLM Key 时） pa_agent.orchestrator.two_stage.TwoStageOrchestrator
         两阶段 LLM 分析 -> decision JSON / records/pending/*.json
      -> （无 Key 时）只跑到“数据 + Prompt 组装”就停下，明确报错，不伪造决策

安全红线（写死在本文件里）：
  * 不 import pa_agent.main / pa_agent.gui / pa_agent.app_context
    （AppContext.bootstrap 会读用户 settings.json、同步各家网关、建数据源）
  * 不调用任何 OKX 命令，不 import subprocess，不下单，不写 live 配置。
    本文件里没有任何 OKX / trade / order 执行代码；执行层是另外的
    pa_agent_bridge.py（默认 dry-run），由人确认后才单独跑。
  * LLM Key 只从环境变量读：PA_LLM_API_KEY，缺省再看 DEEPSEEK_API_KEY。
    Key 绝不写进任何文件，日志里只打印“已提供 / 未提供”，不打印 Key 本身。
  * 无 Key 时不写任何 trade_records，不写任何假决策；PendingWriter
    只在有 Key 且 orchestrator 真正跑完时才由 orchestrator 内部调用，
    而且写到 --out-dir 下（默认 headless_out/records/pending），
    不碰 PA_Agent 仓库自带的 records/ 目录。
  * PyQt6：不安装、不使用。PA Agent 有三处 import 时会拉起 Qt：
      pa_agent/util/__init__.py -> util/event_bus.py (QObject, pyqtSignal)
      pa_agent/orchestrator/__init__.py -> free_chat -> util.threading
        （同样经过 util/__init__.py）
      pa_agent/ai/session_ledger.py (QObject, pyqtSignal)
    本文件在 import pa_agent 之前，先在 sys.modules 里注入一个最小的
    PyQt6 stub（只有 QObject / pyqtSignal 等空壳，emit/connect 均为 no-op），
    仅够 import 通过，不创建任何窗口、不启动 Qt 事件循环。

用法：
  # 无 Key 模式（只验证数据 + Prompt 组装）：
  .venv-pa/bin/python pa_headless_run.py --symbol BTC-USD --timeframe 15m --bars 100

  # 有 Key 模式（跑完整两阶段；Key 只放环境变量，不要写进文件）：
  PA_LLM_API_KEY='...' PA_LLM_MODEL='deepseek-chat' \\
      .venv-pa/bin/python pa_headless_run.py --symbol BTC-USD --timeframe 15m --bars 100

  # 其他可选：
  --out-dir      输出目录（默认 <本文件所在目录>/headless_out）
  --base-url     LLM OpenAI 兼容网关（默认 https://api.deepseek.com）
  --model        模型名（默认取 PA_LLM_MODEL，否则 deepseek-chat）
  --bars         分析用已收盘 K 线根数（默认 100；另有 50 根预热，共拉 160 根）

退出码：
  0  完整两阶段跑完，decision 已落盘
  2  缺 LLM Key：数据 + Prompt 组装已完成并落盘预览，决策未生成（预期行为）
  3  数据拉取 / Prompt 组装失败
  4  有 Key 但 LLM 调用 / 校验失败（看日志，不伪造决策）
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. PyQt6 stub — 必须在任何 pa_agent import 之前注入
# ---------------------------------------------------------------------------

class _DummySignal:
    """No-op stand-in for a Qt signal (emit/connect/disconnect do nothing)."""

    def __init__(self, *args, **kwargs):
        self._args = args

    def emit(self, *args, **kwargs):
        return None

    def connect(self, *args, **kwargs):
        return None

    def disconnect(self, *args, **kwargs):
        return None


def _pyqt_signal(*args, **kwargs):
    return _DummySignal(*args, **kwargs)


class _DummyQObject:
    """No-op stand-in for QObject (accepts any constructor args)."""

    def __init__(self, *args, **kwargs):
        pass


def _install_pyqt6_stub() -> None:
    """Inject minimal fake PyQt6 modules so pa_agent imports without real Qt.

    Any attribute access on the fake QtCore/QtGui/QtWidgets modules returns
    a dummy class, except pyqtSignal which returns a no-op signal instance.
    This is import-time only: no window, no event loop, no GUI is created.
    """
    if "PyQt6" in sys.modules:
        return

    def _make_module(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)

        def __getattr__(attr: str):  # PEP 562, module level
            if attr == "pyqtSignal":
                return _pyqt_signal
            if attr in ("QObject", "QThread", "QTimer"):
                return _DummyQObject
            # Any other Qt class: return a generic dummy class.
            return type(attr, (object,), {"__init__": lambda self, *a, **k: None})

        mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
        # Pre-populate the names pa_agent actually imports at module level.
        mod.QObject = _DummyQObject  # type: ignore[attr-defined]
        mod.pyqtSignal = _pyqt_signal  # type: ignore[attr-defined]
        mod.QThread = _DummyQObject  # type: ignore[attr-defined]
        mod.QTimer = _DummyQObject  # type: ignore[attr-defined]
        return mod

    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.__path__ = []  # mark as package
    qtcore = _make_module("PyQt6.QtCore")
    qtgui = _make_module("PyQt6.QtGui")
    qtwidgets = _make_module("PyQt6.QtWidgets")
    sys.modules["PyQt6"] = pyqt6
    sys.modules["PyQt6.QtCore"] = qtcore
    sys.modules["PyQt6.QtGui"] = qtgui
    sys.modules["PyQt6.QtWidgets"] = qtwidgets


_install_pyqt6_stub()

# ---------------------------------------------------------------------------
# 1. Paths / logging
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
PA_REPO = HERE / "PA_Agent"
if str(PA_REPO) not in sys.path:
    sys.path.insert(0, str(PA_REPO))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("pa_headless")

MISSING_KEY_EXIT = 2


def _mask_key_present() -> str:
    return "已提供（长度不打印，内容不打印）"


def resolve_llm_key() -> str | None:
    """LLM Key 只从环境变量读；两个变量名都接受，PA_LLM_API_KEY 优先。"""
    for name in ("PA_LLM_API_KEY", "DEEPSEEK_API_KEY"):
        v = (os.environ.get(name) or "").strip()
        if v:
            log.info("LLM Key 来源：环境变量 %s：%s", name, _mask_key_present())
            return v
    return None


# ---------------------------------------------------------------------------
# 2. Data: yfinance -> KlineFrame (100 closed bars)
# ---------------------------------------------------------------------------

def fetch_raw(symbol: str, timeframe: str, n: int, source: str):
    """保留交易所给的顺序和每根 K 线的收盘标志。"""
    if source == "okx":
        from pa_agent.data.okx_source import OKXSource
        src = OKXSource()
    else:
        from pa_agent.data.yfinance_source import YFinanceSource
        src = YFinanceSource()

    src.connect()
    try:
        src.subscribe(symbol, timeframe)
        return src.latest_snapshot(n)
    finally:
        try:
            src.disconnect()
        except Exception:
            pass


def fetch_frame(symbol: str, timeframe: str, bars: int, source: str = "yfinance", *, load_raw=None):
    """拉 K 线并建成分析用 KlineFrame，返回 (frame, stats)。"""
    from pa_agent.data.snapshot import build_analysis_frame
    raw = (load_raw or fetch_raw)(symbol, timeframe, bars + 60, source)
    log.info("%s 拉到 %d 根 K 线（newest-first，bars[0] 为未收盘）", source, len(raw))
    if raw:
        log.info(
            "最新一根：ts=%s open=%.2f close=%.2f | 最老一根：ts=%s close=%.2f",
            datetime.fromtimestamp(raw[0].ts_open / 1000, tz=timezone.utc).isoformat(),
            raw[0].open, raw[0].close,
            datetime.fromtimestamp(raw[-1].ts_open / 1000, tz=timezone.utc).isoformat(),
            raw[-1].close,
        )
    frame = build_analysis_frame(list(raw), bars, symbol, timeframe)
    if frame is None:
        raise RuntimeError(
            f"build_analysis_frame 返回 None：已收盘 K 线不足 {bars} 根 "
            f"（拉到 {len(raw)} 根，含未收盘 1 根）"
        )
    stats = {
        "symbol": frame.symbol,
        "timeframe": frame.timeframe,
        "bar_count": len(frame.bars),
        "newest_closed_ts": datetime.fromtimestamp(
            frame.bars[0].ts_open / 1000, tz=timezone.utc
        ).isoformat(),
        "oldest_ts": datetime.fromtimestamp(
            frame.bars[-1].ts_open / 1000, tz=timezone.utc
        ).isoformat(),
        "newest_close": frame.bars[0].close,
        "oldest_close": frame.bars[-1].close,
        "note": ("OKX 永续实时 K 线，与实盘标的一致"
                 if source == "okx" else
                 "yfinance 行情约有 15 分钟延迟，最新收盘价不是实时价，接受此限制"),
    }
    log.info("KlineFrame 建成：%s", json.dumps(stats, ensure_ascii=False))
    return frame, stats


# ---------------------------------------------------------------------------
# 3. Prompt assembly (no LLM call)
# ---------------------------------------------------------------------------

def build_stage1_preview(frame, out_dir: Path):
    """只组装 Stage 1 Prompt，不调 LLM；把预览写进 out_dir。"""
    from pa_agent.config.paths import EXPERIENCE_DIR, PROMPT_DIR
    from pa_agent.config.settings import PromptSettings, Settings
    from pa_agent.ai.prompt_assembler import PromptAssembler
    from pa_agent.records.experience_reader import ExperienceReader

    settings = Settings()
    exp_reader = ExperienceReader(experience_dir=EXPERIENCE_DIR)
    assembler = PromptAssembler(
        prompt_dir=PROMPT_DIR,
        experience_reader=exp_reader,
        prompt_settings=settings.prompt,
    )
    messages = assembler.build_stage1(frame, analysis_mode="original")
    assert len(messages) == 2, f"Stage 1 应为 [system, user] 两条，实际 {len(messages)} 条"
    preview = {
        "stage": "stage1_prompt_only_no_llm_call",
        "symbol": frame.symbol,
        "timeframe": frame.timeframe,
        "bar_count": len(frame.bars),
        "messages": [
            {"role": m["role"], "chars": len(m.get("content", ""))}
            for m in messages
        ],
        "system_preview_first_300_chars": messages[0]["content"][:300],
        "user_preview_first_800_chars": messages[1]["content"][:800],
        "user_preview_last_500_chars": messages[1]["content"][-500:],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "stage1_prompt_preview.json"
    p.write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Stage 1 Prompt 已组装：system %d 字符，user %d 字符，预览见 %s",
             len(messages[0]["content"]), len(messages[1]["content"]), p)
    return assembler, exp_reader, settings, messages


# ---------------------------------------------------------------------------
# 4. Full two-stage run (only with a real LLM key)
# ---------------------------------------------------------------------------

def run_full_two_stage(frame, assembler, exp_reader, settings, out_dir: Path,
                       api_key: str, base_url: str, model: str):
    """有 Key 时才走完整两阶段；PendingWriter 写到 out_dir，不碰仓库 records/。"""
    from pa_agent.ai.client_factory import create_ai_client
    from pa_agent.ai.json_validator import JsonValidator
    from pa_agent.ai.router import route_strategy_files
    from pa_agent.config.settings import AIProviderSettings
    from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
    from pa_agent.records.pending_writer import PendingWriter
    from pa_agent.util.threading import CancelToken

    provider = AIProviderSettings(
        model=model, base_url=base_url, api_key=api_key,
        thinking=False, reasoning_effort="low",
    )
    settings = settings.model_copy(update={"provider": provider})
    client = create_ai_client(provider)
    validator = JsonValidator(settings)
    pending_writer = PendingWriter(
        pending_dir=out_dir / "records" / "pending",
        event_bus=None,
        api_key="",  # 不把 Key 交给 writer 做脱敏以外的事；record 里不写 Key
    )
    orchestrator = TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        validator=validator,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )
    events: list[str] = []
    record = orchestrator.submit(
        frame=frame,
        cancel_token=CancelToken(),
        on_event=lambda e: events.append(e.name),
    )
    log.info("orchestrator 事件：%s", events)

    s1 = record.stage1_diagnosis or {}
    s2 = (record.stage2_decision or {}).get("decision", {}) if isinstance(
        record.stage2_decision, dict) else {}
    terminal = (record.stage2_decision or {}).get("terminal", {}) if isinstance(
        record.stage2_decision, dict) else {}
    # 下根 K 线 / 下一周期预期不在 decision 子字典里，在 stage2_decision 同级，
    # 摘要里单独抄出来，周期脚本（Tier 2）和日报直接读摘要就能拿到。
    s2_full = record.stage2_decision if isinstance(record.stage2_decision, dict) else {}
    summary = {
        "symbol": frame.symbol,
        "timeframe": frame.timeframe,
        "events": events,
        "stage1": {
            "cycle_position": s1.get("cycle_position"),
            "direction": s1.get("direction"),
            "gate_result": s1.get("gate_result"),
            "diagnosis_confidence": s1.get("diagnosis_confidence"),
        },
        "stage2_terminal": terminal,
        "stage2_decision": {
            "order_direction": s2.get("order_direction"),
            "order_type": s2.get("order_type"),
            "entry_price": s2.get("entry_price"),
            "stop_loss_price": s2.get("stop_loss_price"),
            "take_profit_price": s2.get("take_profit_price"),
            "take_profit_price_2": s2.get("take_profit_price_2"),
            "trade_confidence": s2.get("trade_confidence"),
            "next_bar_prediction": s2_full.get("next_bar_prediction"),
            "next_cycle_prediction": s2_full.get("next_cycle_prediction"),
        },
        "usage_total": record.usage_total,
        "exception": record.exception,
        "note": "本文件只是决策摘要；完整 record 在 out_dir/records/pending/*.json。"
                "本 runner 不下单、不调用 OKX，执行层见 pa_agent_bridge.py（默认 dry-run）。",
    }
    p = out_dir / "decision_summary.json"
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("决策摘要已写：%s", p)
    log.info("决策摘要：%s", json.dumps(summary, ensure_ascii=False))
    if record.exception:
        return 4
    return 0


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PA Agent headless runner (no GUI, no orders)")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--bars", type=int, default=100)
    ap.add_argument("--source", choices=["yfinance", "okx"], default="yfinance",
                    help="数据源：yfinance（美股）或 okx（OKX 永续实时 K 线）")
    ap.add_argument("--stance",
                    choices=["conservative", "balanced", "aggressive", "extreme_aggressive"],
                    default="balanced",
                    help="交易倾向：conservative 保守 / balanced 均衡（默认）/ aggressive 激进 / extreme_aggressive 极度激进（强制给方向）")
    ap.add_argument("--out-dir", default=str(HERE / "headless_out"))
    ap.add_argument("--base-url", default=os.environ.get("PA_LLM_BASE_URL", "https://api.deepseek.com"))
    ap.add_argument("--model", default=os.environ.get("PA_LLM_MODEL", "deepseek-chat"))
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    log.info("PA Agent 无头运行：symbol=%s timeframe=%s bars=%d out_dir=%s",
             args.symbol, args.timeframe, args.bars, out_dir)
    log.info("Qt：使用内置 stub，不安装、不启动真实 PyQt6；不 import GUI。")
    log.info("OKX：本文件不调用 OKX、不下单、不写 live 配置。")

    # Step 1: import 冒烟（确认不依赖真实 Qt）
    try:
        import pa_agent.orchestrator.two_stage  # noqa: F401
        import pa_agent.data.yfinance_source  # noqa: F401
        import pa_agent.data.okx_source  # noqa: F401
        import pa_agent.ai.deepseek_client  # noqa: F401
        log.info("import 冒烟通过：two_stage / yfinance_source / okx_source / deepseek_client 均可导入，"
                 "未使用真实 PyQt6。")
    except Exception as exc:
        log.error("import 冒烟失败：%s", exc)
        return 3

    # Step 2: 拉 K 线
    try:
        frame, stats = fetch_frame(args.symbol, args.timeframe, args.bars, args.source)
    except Exception as exc:
        log.error("拉 K 线失败：%s", exc)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kline_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Step 3: 组装 Stage 1 Prompt（不调 LLM）
    try:
        assembler, exp_reader, settings, _messages = build_stage1_preview(frame, out_dir)
    except Exception as exc:
        log.error("Prompt 组装失败：%s", exc, exc_info=True)
        return 3
    if args.stance != "balanced":
        settings = settings.model_copy(update={
            "general": settings.general.model_copy(
                update={"decision_stance": args.stance})})
        log.info("交易倾向已覆盖为：%s（默认 balanced）", args.stance)

    # 下根 K 线概率（用户 2026-11-28 20:24 要）：PA 默认关掉它以省 token，
    # 开启后 Stage 2 会产出 next_bar_prediction（方向 + 阳/阴/平概率），
    # 写入 decision_summary.json / records，供 Tier 2 和日报用。
    settings = settings.model_copy(update={
        "general": settings.general.model_copy(
            update={"enable_next_bar_prediction": True})})

    # Step 4: 缺 Key 就停在这里
    api_key = resolve_llm_key()
    if not api_key:
        log.error(
            "缺 LLM Key，已停在“数据 + Prompt 组装”这一步，未生成任何决策，"
            "未写任何 trade_records。\n"
            "下一步需要：把 LLM Key 放进环境变量再跑一次，例如：\n"
            "  PA_LLM_API_KEY='你的Key' PA_LLM_MODEL='deepseek-chat' "
            ".venv-pa/bin/python pa_headless_run.py --symbol BTC-USD --timeframe 15m --bars 100\n"
            "只支持 OpenAI 兼容网关（默认 DeepSeek https://api.deepseek.com）。"
            "不要把 Key 写进任何文件、不要发在聊天里。"
        )
        return MISSING_KEY_EXIT

    # Step 5: 有 Key 才跑完整两阶段
    return run_full_two_stage(frame, assembler, exp_reader, settings, out_dir,
                              api_key, args.base_url, args.model)


if __name__ == "__main__":
    raise SystemExit(main())
