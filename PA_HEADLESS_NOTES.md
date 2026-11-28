# PA Agent 无头跑通笔记（VM，2026-11-28 03:25–03:35 CST）

目标：不用 GUI、不下单、不用任何真 Key，把 PA Agent 的决策层在 VM 上跑通到
“数据 + Prompt 组装”，有 Key 时再走完整两阶段。执行层仍是
`pa_agent_bridge.py`（默认 dry-run），与本 runner 完全分开。

## 1. 已跑通的（有实测输出）

### 1.1 venv：`.venv-pa`（Python 3.12.3，约 302 MB）
- 位置：`~/workspace/okx-demo-setup/.venv-pa`
- 已装（`pip list` 核实，无 PyQt / PySide）：
  numpy 2.5.5、pandas 3.1.1、openai 3.60.0、tiktoken 0.14.0、
  jsonschema 4.26.0、pydantic 2.14.4、yfinance 1.8.0、
  cryptography 50.0.2、curl_cffi 0.17.0、httpx 0.29.0（+ httpx2 2.16.2，
  requests 2.34.2 为 yfinance 依赖）。
- 故意没装：PyQt6、MetaTrader5、pywin32（Windows 专属）、akshare / tushare /
  baostock（A 股源，本链路用不到）。
- 之前 OKX CLI 已装好，与此 venv 无关。

### 1.2 OKX 公共 K 线（无需 Key）
- `okx market candles BTC-USDT --bar 15m --limit 100` 能跑，`--json` 也能跑。
- 实测最新一根 15m：2026-11-27 19:15（UTC）开 59850.4 / 收 59965.8；
  与此前 `okx market ticker BTC-USDT` 测到的 59968.3 一致。

### 1.3 yfinance BTC-USD 15m K 线（`YFinanceSource`）
- `YFinanceSource.connect() / subscribe("BTC-USD", "15m") / latest_snapshot(160)`
  一次拉到 160 根，耗时约 22 秒。
- 最新一根（未收盘）：2026-11-27T19:15:00Z，开 59768.22 / 收 59919.37；
  最老一根：2026-11-26T03:30:00Z，收 60633.47。
- `build_analysis_frame(..., 100, ...)` 建成 KlineFrame：100 根已收盘 K 线，
  最新收盘 2026-11-27T19:00:00Z 收 59768.21，最老 2026-11-26T18:15:00Z 收 60629.27。
- 限制已接受：yfinance 行情约有 15 分钟延迟，且是 Yahoo 的 BTC-USD，
  与 OKX 的 BTC-USDT 现货价不是同一口径（当时 OKX 15m 收 59965.8，
  yfinance 最新收盘 59768.21），只做决策层输入，不做跨源比价。

### 1.4 import 冒烟：不依赖真实 Qt
- `pa_agent.orchestrator.two_stage`、`pa_agent.data.yfinance_source`、
  `pa_agent.ai.deepseek_client` 三个模块在无 PyQt6 的 venv 里均可导入。
- 关键在 `pa_headless_run.py` 开头的 PyQt6 stub（见 §2）。

### 1.5 无 Key 模式：runner 按设计停下，退出码 2
- 命令（已实测）：
  `env -u PA_LLM_API_KEY -u DEEPSEEK_API_KEY ./.venv-pa/bin/python pa_headless_run.py --symbol BTC-USD --timeframe 15m --bars 100`
- 输出：Stage 1 Prompt 已组装，system 27,668 字符，user 93,938 字符，
  预览写进 `headless_out/stage1_prompt_preview.json`；
  随后明确报错“缺 LLM Key”，退出码 2。
- 落盘只有两份文件：`headless_out/kline_stats.json`、
  `headless_out/stage1_prompt_preview.json`。
  没有生成任何 decision，没有写任何 trade_records，
  `PA_Agent` 仓库 `git status` 干净，`records/pending/` 为空。
- 安全核查：venv 里无 PyQt/PySide；runner 里无 `subprocess` import，
  无任何 OKX 调用代码；`~/.okx/config.toml` 不存在，runner 从未创建或改动它。

## 2. 卡住的地方（具体报错 / 原因 / 怎么绕的）

### 2.1 真正的卡点：PA Agent 的 import 链会拉起 PyQt6
三个地方在 import 时就会碰 Qt，即使完全不用 GUI：
- `pa_agent/util/__init__.py` 会 `from pa_agent.util.event_bus import EventBus`，
  而 `event_bus.py` 开头就是 `from PyQt6.QtCore import QObject, pyqtSignal`。
- `pa_agent/orchestrator/__init__.py` 会 import `free_chat`，
  `free_chat` 又 import `pa_agent.util.threading`，同样经过 `util/__init__.py`。
- `pa_agent/ai/session_ledger.py` 也是 `from PyQt6.QtCore import QObject, pyqtSignal`。
- `pa_agent/main.py` 本身更是第一行就 `from PyQt6.QtWidgets import QApplication`，
  所以必须绕过它，不能直接跑 `run.py` / `pa_agent.main`。

绕法（已在 `pa_headless_run.py` 里实现，不是装 Qt）：
在任何 `pa_agent` import 之前，先在 `sys.modules` 注入最小 PyQt6 stub：
`PyQt6` / `PyQt6.QtCore` / `PyQt6.QtGui` / `PyQt6.QtWidgets`，
`QObject` / `QThread` / `QTimer` 为空壳类，`pyqtSignal(...)` 返回
emit/connect/disconnect 均为 no-op 的信号对象。只够 import 通过，
不创建窗口、不启动 Qt 事件循环。`EventBus` / `SessionTokenLedger`
在无头模式下本来就不会被真正使用（runner 传 `event_bus=None`，
也不实例化 ledger）。

### 2.2 无 LLM Key：按设计停在 Prompt 组装（不是 bug）
- 实测退出码 2，见 §1.5。runner 不伪造决策、不写假的 trade_records。
- 注意：测试期间 MEMORY.md 刚更新了一条——DeepSeek 已于 2026-11-28
  经 secure vault 接入（custom.deepseek，api.deepseek.com，Bearer），
  并验证过 models 列表 + deepseek-flash 聊天测试（44 tokens，回复 OK），
  称该 Key 就是给 VM 上 PA Agent 决策层用的、只接 OKX 模拟盘、dry-run 先行。
  但本任务的授权是“Key 从环境变量读，缺 Key 就停”，没有授权我去
  vault 里取 Key 的值，所以我没有取、没有用，仍按无 Key 模式测完。
  下一步由主 agent 按已有的 vault 流程把 Key 以环境变量形式
  交给 runner（见 §3），不要把 Key 写进任何文件。

### 2.3 模型名有个待确认的点：`deepseek-chat` vs `deepseek-flash`
- PA Agent 自身默认模型是 `deepseek-flash`（`pa_agent/config/settings.py:18`，
  `model: str = "deepseek-flash"`，`base_url` 默认 `https://api.deepseek.com`）。
- 但 `deepseek_client.py` 注释里写的是：方舟（Ark）网关会把
  `deepseek-flash` 这类习惯名自动翻译成真实模型 ID；原生 DeepSeek
  API 的模型名一般是 `deepseek-chat` / `deepseek-reasoner`。
- MEMORY 里那次验证用的是 `deepseek-flash` 且通过了，说明 vault 那条
  链路接受这个名字（可能是网关做了映射），我这边没有用 Key 实测，
  不能断定在原生 `api.deepseek.com` 上直接传 `deepseek-flash` 一定能用。
- runner 的默认值是保守的：`--model deepseek-chat` + `--base-url
  https://api.deepseek.com`。如果要与 PA 默认 / 那次验证保持一致，
  跑的时候显式传 `PA_LLM_MODEL=deepseek-flash`；若返回模型不存在
  （404 / model not found），再改回 `deepseek-chat`。

### 2.4 小问题：`SyntaxWarning: invalid escape sequence '\d'`
- 来自仓库自带的 `pa_agent/ai/incremental_shift.py:1`（模块 docstring 里
  的 `\d`）。只是警告，不影响运行，是上游仓库的既有问题，不用修。

## 3. 下一步需要什么（按顺序）

1. **LLM Key（必需，才能跑完整两阶段）**：OpenAI 兼容网关的 Key，
   只通过环境变量给 runner，不要写进文件、不要发在聊天里：
   ```bash
   cd ~/workspace/okx-demo-setup
   PA_LLM_API_KEY='你的Key' PA_LLM_MODEL='deepseek-flash' \
     ./.venv-pa/bin/python pa_headless_run.py --symbol BTC-USD --timeframe 15m --bars 100
   ```
   或用 `DEEPSEEK_API_KEY` 这个变量名（runner 两个都认，`PA_LLM_API_KEY` 优先）。
   可选：`PA_LLM_BASE_URL`（默认 `https://api.deepseek.com`）。
   跑通的标志：退出码 0，`headless_out/decision_summary.json` 里有
   stage1 的 `cycle_position / direction / gate_result` 和 stage2 的
   `order_direction / order_type / entry_price / stop_loss_price /
   take_profit_price / trade_confidence / terminal.outcome`，
   完整 record 在 `headless_out/records/pending/*.json`。
   注意：runner 里 `thinking=False, reasoning_effort="low"`，是为了让
   DeepSeek 系模型优先返回合规 JSON；如需思考模式再调。
2. **OKX 模拟盘 Key（接执行层时才需要，决策层不需要）**：
   OKX 官网 Trade > Demo Trading > Personal Center > Demo Trading API
   创建，权限只开 Read + Trade，别开 Withdraw，填进 `~/.okx/config.toml`
   的 `[profiles.demo]`（模板见 `config.toml.template`）。
   然后先 `okx --profile demo account balance` 验连通性，
   再用 `pa_agent_bridge.py` 的 dry-run 看翻译出的命令，
   人确认后才加 `--execute` 下模拟单。
3. **不要做的事**：不要在 runner 里加 OKX 调用、不要把 live profile
   写进配置、不要把 Key 写进 `headless_out/` 或任何文件。

## 4. 如果改用 TradingView 数据源，要改哪里

只改数据层，决策层（PromptAssembler / TwoStageOrchestrator）不用动：
- 换源：`pa_headless_run.py` 的 `fetch_frame()` 里，把
  `YFinanceSource` 换成 `pa_agent.data.tradingview.TradingViewSource`
 （`pa_agent/data/factory.py:create_data_source("tradingview")` 也是这个类）。
- 装依赖：venv 里补装 tvdatafeed，
  `pip install git+https://github.com/rongardF/tvdatafeed.git`
 （PA 的 `pyproject.toml` 就是这么写的；当前 venv 里没有它）。
- 符号映射：TradingView 用交易所+品种，如 `set_exchange("OKX")` 后
  subscribe `"BTCUSDT"`（yfinance 是 `"BTC-USD"`）；timeframe 写法
  与现在一样（`"15m"`）。
- 账号：`TradingViewSource(username="", password="")`，空串就是匿名登录；
  匿名有频率/历史长度限制，需要更稳再填 TradingView 账号密码
  （同样只放环境变量，不要写进文件）。
- 延迟会变好：TradingView 是实时/近实时行情，不像 yfinance 约 15 分钟延迟；
  但 tvdatafeed 是非官方爬取接口，比 yfinance 更容易被限流/断连，
  要做好重试和失败时回落到 yfinance。
- 其余不变：`build_analysis_frame`、Prompt 组装、orchestrator、
  `decision_summary.json` 的字段、`pa_agent_bridge.py` 的映射
  （`BTCUSDT -> BTC-USDT`）都不用改。

## 5. 文件清单

- `~/workspace/okx-demo-setup/pa_headless_run.py` —— 无头 runner（本次新建）
- `~/workspace/okx-demo-setup/.venv-pa/` —— venv（Python 3.12.3，约 302 MB）
- `~/workspace/okx-demo-setup/headless_out/kline_stats.json` —— 实测 K 线统计
- `~/workspace/okx-demo-setup/headless_out/stage1_prompt_preview.json` —— Stage 1 Prompt 预览（system 27,668 字符 / user 93,938 字符，只含前/后片段，不含 Key）
- `~/workspace/okx-demo-setup/pa_agent_bridge.py` —— 已有的桥接脚本（未改动，默认 dry-run）
- `~/workspace/okx-demo-setup/PA_Agent/` —— 克隆的仓库，未改动（`git status` 干净）
