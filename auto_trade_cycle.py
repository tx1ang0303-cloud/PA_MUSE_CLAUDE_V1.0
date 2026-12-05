#!/usr/bin/env python3
"""多标的自动交易单周期：防护检查 -> 熔断 -> 每标的 PA 分析 -> Tier 分流 -> 桥接执行。

由调度每 5 分钟跑一次（VM 上没有 crontab）。下面是当前配置（改动历史看 git log）。版本号见 CONFIG_VERSION。
  信号来源（SIGNAL_SOURCE，2026-11-29 r2.5 用户定“直接去掉 LLM”）：
    "off"：不调用 LLM、不开新仓，只做防护（持仓的止盈止损、保本、时间止损、熔断照常）；
    "llm"：原来的 PA + LLM 两阶段分析（下面 Tier 分流的说明都是这个模式的）；
    "rules"（r2.6 起，用户定“不做影子模式，直接上线”）：Brooks 规则引擎（brooks_rules.py）给突破单形态，
    周期每 5 分钟检查是否触发，触发后经同一套护栏市价执行，半仓起步（RULES_MARGIN_FACTOR）。
    r2.7 起币和股票分开两套规则（MARKET_RULES）：币 1H 结构 + 15m 提前单；股票日线 520 定方向、
    15m 入场、收盘前平仓不过夜。两套都按“均衡”档，总额度 300 共用。
    r3.0 起股票另有区间系统（RANGE_*）：正股不交易的时段，在走出来的区间两头挂只做挂单的限价单，往复做；
    r3.1 起币也跑区间系统（24 小时），和币的顺势系统按标的互斥（同一个币同一时间只走一套）。
  规则引擎影子模式（RULES_SHADOW，2026-11-29 r2.6）：信号关闭时，PA 轮次照常选标、预筛，改跑
    brooks_rules（按《交易二元决策树》串起现有程序的判断，不调用模型），本来会下的单记进
    rules_shadow.jsonl，不下单。
  交易模式（active_modes，2026-11-29 r2.2 用户选方案 A）：
    stocks：美股常规时段（美东 09:30–16:00；休市日不做、提前收盘日到 13:00，见 US_MARKET_HOLIDAYS），股票/ETF 永续
    crypto：全天 24 小时（CRYPTO_ALL_DAY=True）；r2.4 起每个 PA 轮次从币池按 15m 波动取前 3 个分析
            （CRYPTO_ROTATE），防护的基础集合仍是 BTC/ETH/SOL
    美股时段两个模式同时生效（r3.8 起最多 5 股票 + 5 币）；PA 周期统一 15m，只在每个 15 分钟块的前 5 分钟跑一次，
    其余轮次只做防护
    跑 PA 前预筛：连续亏损暂停的、15m ATR 低于 PA_SKIP_ATR_PCT 的跳过（省 token）；
    PA 并行跑，每批最多 MAX_PARALLEL_PA 个，避免长时间占锁耽误防护
  选标：股票池 SOXL/TQQQ/NVDA/TSLA/PLTR/MSTR/COIN/QQQ（r3.8 起加上按交易所成交额挑的候选，见 universe.py），
    按 24h 振幅取前 MAX_SLOTS 个，同一相关组（CORRELATION_GROUPS）先只取 1 个、不够再补；每个美股交易日开盘后首轮重排，整个时段内不换
    （r2.3 起按美东日期缓存；原来按北京日期，北京 0 点正好在美股盘中，会盘中换票），selection.json 缓存。
    落选但有持仓/挂单/算法单的池内标的，防护照常管。
  Tier 分流（信心为 PA 统一标尺，最高 80，强信号 60–80）：
    Tier 1：outcome=trade 且信心 >= MIN_CONFIDENCE，全仓限价；逆 1H 趋势否决；反向持仓先市价平掉再开
    Tier 2a：TIER2_MIN_CONFIDENCE <= 信心 < MIN_CONFIDENCE，下一周期预期与主方向不反向 + 趋势过滤，半仓
    Tier 2b：仅当模型 outcome=wait 时，按下一周期预期 + 支撑阻力合成限价单，半仓；
             TIER2B_MODE="shadow" 时只记录（tier2b_shadow.jsonl），不下单
  对冲：ALLOW_HEDGE=False 时，已有反向仓位的 Tier 2a/2b 信号直接跳过，不开对冲仓
  执行：限价单等回踩（市价单曾因成交价偏离计划价毁掉盈亏比而撤回）；
    桥接下单前核对实时价偏离 <= 2%，主单未成交不挂 OCO；杠杆由桥接 dynamic_leverage 按止损距离、
    信心与本脚本的趋势×波动倍数决定
  风控：r3.7 起规则单 / 区间单按风险定仓（RISK_PER_TRADE_PCT，单笔 MAX_TRADE_MARGIN），总额度 MAX_TOTAL_MARGIN；
    入场到止损 < MIN_RISK_PCT 不做；2 小时内 2 次亏损平仓暂停该标的；每日熔断阈值见 trade_guard
  防护（每轮先跑，见 trade_guard）：撤过期/偏离挂单、保护单对账、保本、时间止损、裸仓补保护单
  记录：每次调用桥接下单写 trade_journal.jsonl（带 CONFIG_VERSION 与 Tier；r2.3 起带 epoch，
    便于和 OKX 平仓记录按时间对上），供按版本、按 Tier 统计盈亏；进入 PA 的标的在日志里记 15m 波动
本脚本不打印、不保存任何 API Key / Secret / Passphrase。
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, time as dtime, timedelta, timezone
from types import SimpleNamespace
from pathlib import Path
import brooks_rules

BASE = Path(os.environ.get("PA_BASE_DIR") or "/home/hatch/workspace/okx-demo-setup")
VENV_PY = Path(sys.executable) if os.environ.get("PA_BASE_DIR") else (BASE / ".venv-pa" / "bin" / "python")
LOG = BASE / "auto_trade.log"
RISK_PER_TRADE_PCT = 0.04   # r3.10 A 档（用户 2026-11-30“靠到我的量级大概要怎么调整，收益快，风险可控”“那就按A来先，师傅可以稍微再放大一些？4%？”）：1% → 4%
#   （r3.7 用户“总仓位不变的情况下，你可以动态调整每个标的的购买量，不再限制”，选 1%；r3.9“适当放大”1.5% 没单独上线）
#   确认单每单打到结构止损（含成本）最多亏总额度的 4%（20 USDT）；提前 / 15m / 区间 / 休市股票按档位系数折半（10），
#   试仓四分之一（5），周线参考再减
MAX_DAY_RISK_USDT = 90.0    # r3.10：当天已亏的 + 所有在做的单打到止损会亏的，合计不超过它（= 每日熔断线
                            #   trade_guard.DAILY_LOSS_LIMIT）；超了新单缩小，剩得太少就不做
MAX_TRADE_MARGIN = 200.0    # r3.7：单笔保证金上限（防极窄止损算出过大的仓位）；每标的 150、每单固定 100/50 不再限制
RISK_REF_FACTOR = 0.5       # r3.7：档位系数 0.5（确认单）对应 RISK_PER_TRADE_PCT，其他档位按系数比例折算（审查修正：不跟着
                            #   RULES_MARGIN_FACTOR 变）
RISK_MIN_MARGIN = 5.0       # r3.7：额度只剩一点时，剩余可用的保证金低于它（也低于这单本来要的）就不做
MAX_TOTAL_MARGIN = 500.0  # r3.3（用户 2026-11-30“我总共给你500的额度”，选“交易总额度 500 USDT”，单笔大小不变）：300→500；用户的手动仓不占这个额度（原 2026-11-29 定 200→300）
# r3.13（用户 2026-11-30“如果有盈利，是否盈利部分可以加到总额度里”，选“盈加亏减、封顶 1000”）：动态总额度 =
# clamp(基础 MAX_TOTAL_MARGIN + 累计已实现系统单净盈亏, QUOTA_FLOOR, QUOTA_CAP)——赚了往上、亏了往下（回撤自动降风险）。
# 每单 4% 和每日上限都按动态额度比例走（每日上限比例 = MAX_DAY_RISK_USDT / MAX_TOTAL_MARGIN = 0.18）。封顶 1000，
# 再大要用户往账户转钱（沿用 B 档约定）。实际额度 / 每日上限走访问器 total_margin() / day_risk_limit()（下面 refresh_quota
# 每轮更新 _DYN_*）；基础常量 MAX_TOTAL_MARGIN / MAX_DAY_RISK_USDT 保持锁定值不变。只算已平仓系统单、不含手动仓 / 浮盈。
QUOTA_FLOOR = 250.0   # 动态额度地板：回撤后最低做到这个额度
QUOTA_CAP = 1000.0    # 动态额度封顶
QUOTA_EXCESS_RISK_RATIO = 0.10  # r3.16（用户 2026-12-01“标准收紧”）：额度超过基础 500 的部分，每日风险上限只按 0.10 增长（不再按 0.18 等比），封顶 1000 处日上限 ≈140（14%）而非 180（18%）；回撤（额度<500）仍按 0.18 等比降
_DYN_TOTAL_MARGIN = MAX_TOTAL_MARGIN   # refresh_quota 每轮更新；没刷新过就是基础额度
_DYN_DAY_RISK = MAX_DAY_RISK_USDT
# 2026-11-29 审查：PA 信心改为统一标尺（最高 80，四项核心条件全满足的强信号 60–80）。
# 旧标尺被提示词锚在 25–59，所以 11-28 10:11 从 60 降到 50；新标尺下 50–59 是「合格但有瑕疵」，
# 全仓只给 >=60 的强信号。这不是回退到 11-28 之前的设置，而是标尺变了。
MIN_CONFIDENCE = 60
# Tier 2 预期单（用户 2026-11-28 10:33 批准 Tier 2a + 2b，半仓）：
# 概率永远到不了 100%（下一周期最高形态概率从没超过 40%），所以不等确定，
# 按期望值 + 仓位做：Tier 2 一律半仓，单笔风险不变，熔断兜底。
TIER2_MIN_CONFIDENCE = 50  # 2026-11-29 审查：Tier 2a 为 50–59 分的计划（原 40；新标尺下 40–49 是弱信号，不做）
TIER2_MARGIN_FACTOR = 0.5   # Tier 2 一律半仓
TIER2B_SYNTH_CONFIDENCE = 50  # Tier 2b 合成计划的标注信心；须 >= TIER2_MIN_CONFIDENCE，否则会被桥接的最低信心校验拦掉（原 45）
# Tier 2b 位置带分标的（用户 2026-11-28 11:34 定）：现价离支撑/阻力不能超过该值，中间位置不追。
# 甜品档位来自 300 根 15m 的 60 分钟成交概率：币 0.3%（~50%）、股票/ETF 0.75%（~60%）。
TIER2B_MAX_DIST = 0.005  # 用户 2026-11-28 11:49 全放宽：放回统一 0.5%
# （11:34 曾分标的币 0.3% / 股票 0.75%，11:49 用户定全放宽回 0.5%）
# 最小风险下限：入场到止损的距离低于该比例的计划不做。适用于 Tier 1/2a（PA 计划）和 Tier 2b（构造计划）。
# 2026-11-28 13:40 定为 0.15%（实测 XRP Tier 2b 风险 0.03%、LINK 0.17% 的单，打到 TP1 也是亏的）。
# 2026-11-29 审查提到 0.3%：往返成本约 0.07–0.1%，止损 0.15% 时成本占 R 的 47–67%，
# TP1=2R 时扣费后要 49–56% 胜率才保本；0.3% 时成本约占 0.23–0.33R。
# 提示词（decision_stance / prompt_assembler）写的「≥ 入场价的 0.3%」须与这里一致（tests/ 有测试检查）。
MIN_RISK_PCT = 0.003

# 2026-11-29 审查新增的开关与记录：
ALLOW_HEDGE = False  # False：已有反向仓位时 Tier 2a/2b 不开对冲仓，直接跳过（Tier 1 仍是先平反向仓再开）
TIER2B_MODE = "shadow"  # "shadow" 只记录本来会下的单、不下单；回放验证期望为正后再改 "live"
# r5.0.3：修复 brooks_rules.decide 在 macro_trend_3r 下被 trade_metrics 2R 上限拦截（0 信号 bug），并保留美股时段 stocks 独立运行。
CONFIG_VERSION = "2026-12-05-r5.0.3"  # 每次改参数或逻辑都更新（r4.0：试仓档关闭（TRIAL_ENABLED=False）+ 动态筛选关闭、固定 8+8 核心池（用户 2026-12-02“在 3.28 基础上去掉试仓，改为核心池，直接变为 4.0”）；其余继承 r3.28（MAX_TRIGGERS=5、RANGE_LOOKBACK=60、r3.26/26.1 修复）。r3.28：趋势 MAX_TRIGGERS 3→5(用户「做好3.28」)——回撤里已触发几次判"趋势可能转弱"停手的上限 3→5。趋势闸回测 审查/trend_gate_sweep.py：币-顺势 总R +2.65→+46.7、胜率 36%→44%、信号更多(强趋势磨升时第4/5次回撤触发反而更好、SOXL 类错过的就是这段)；留 5 不设不限、保趋势衰竭/瀑布安全阀；仅改此一条，闸4 量比小正(币0.7)、闸6 RR 不清晰、闸1/2/3(不在回撤/K1定义/已触发)代码级待后续。r3.27：区间 RANGE_LOOKBACK 100→60(用户「改成 60 先」)——回测 审查/range_lookback_sweep.py 显示 60 与 100 合格区间数≈持平(748 vs 769)、期望在噪声内(48 反更差=非单调)，降更短(48/36)合格数反降+更多被最小止损门砍；碰沿次数 RANGE_MIN_TOUCHES=2 与前后三分之一结构闸不动；同步解锁 test_safety_bounds 的 LOCKED_R30_ENGINE。r3.26.1：GPT 复核 r3.26 发现 3 条修不彻底(只改单元/本地路径、漏并行生产路径)，本版全补完——#2 撤单先查状态、状态未知/仍live 都不释放预留(原先读成交量后再查状态、第二次查询失败会误释放)；#3 回踩单只走每轮检查、不挂交易所条件单(交易所条件单在回踩价就触发、绕过突破确认)；#4 runner 端到端穿进 detail/state(原 detail 无 runner→尾仓是空操作)+attach_missing_oco/reconcile 按「持仓−固定尾仓」定量(原对账把尾仓当差额重分成满仓、r3.18 从没真生效)，尾仓按原始开仓张数固定。r3.26：GPT 执行层审查修复 5 项——①杠杆命令硬失败也停不下主单、②撤单补"待终态确认"再释放预留、③回踩单先确认突破再等回踩入场、④runner 单给末段留尾仓(r3.18 才真生效)、⑤r3.25 抢占门槛改"挂得久为主+期望护栏+埋点"(原 0.30R 数学不可达=死功能)；r3.25：额度抢占/撤旧换新——更优的新区间信号被"额度不够"挡住时，撤掉别的标的上期望更低、挂够久、记录了期望的旧区间单腾额度，三重保守闸，只动区间挂单；r3.24.2：只读工具改动、交易逻辑不变——export_history 加 --insts CLI，可拉动态筛进来的山寨 ZEC/ENA/UNI 等历史供"高波动→只做区间"选标调整回测验证；r3.24.1：P0-1 回测收敛去质量闸留量闸 + export_data 上传带 sha 修 422；r3.24：对抗式深度审计修复 9 项）
TRADE_JOURNAL = BASE / "trade_journal.jsonl"  # 每次调用桥接下单的执行意图记录（一行一条 JSON）
TIER2B_SHADOW_LOG = BASE / "tier2b_shadow.jsonl"  # Tier 2b 影子单记录

TIMEFRAME_STOCKS = "15m"  # 股票/ETF PA 周期
# 2026-11-29 r2.2（用户选方案 A）：币也改为 15m。r2 上线后被否的单，5m 结构止损只有入场价的
# 0.05%–0.16%，往返成本是风险的 0.6–2.2 倍；15m 结构更宽，更容易满足 0.3% 最小止损，调用次数也降到 1/3。
TIMEFRAME_CRYPTO = "15m"
# 2026-11-29 r2.2：币全天 24 小时运行（股票仍只在美股时段）。改回 False 即恢复“周末晚间才做币”。
CRYPTO_ALL_DAY = True
# 省 token 的预筛：15m ATR 占价格低于该比例时跳过这一轮 PA（不调用模型）。
# 结构止损通常是 1–2 个 ATR，ATR 低于 0.15% 时几乎不可能满足 0.3% 的最小止损，调用了也是被否。
PA_SKIP_ATR_PCT = 0.0015
# 并行跑 PA：美股时段股票和币同时分析最多 6 个标的，顺序跑要 6 分钟以上，期间周期一直占着锁，
# 后面每 5 分钟的防护（给刚成交的仓位补保护单、移保本）会被跳过。每批最多 3 个子进程。
MAX_PARALLEL_PA = 3
PA_TIMEOUT_SEC = 300
# 2026-11-29 r2.4（用户批准「1和2都修改」）：币按 15m 波动轮换。每个 PA 轮次从币池 POOL_CRYPTO 里
# 按 15m 波动从大到小，依次过预筛（连亏暂停、波动低于 PA_SKIP_ATR_PCT 的不要），取前 CRYPTO_SLOTS 个分析。
# 原来固定 BTC/ETH/SOL，其中一个波动太小就白占名额（周末 BTC 15m 波动 0.14% 每轮被跳过）。
# 每轮最多 3 个币，token 上限不变（原来被跳过的名额现在会被顶上，平均会略多）。
# 防护的基础集合仍是 BTC/ETH/SOL；轮换到的其他币有挂单/持仓时，防护照常管（live_pool_insts）。
CRYPTO_ROTATE = True
CRYPTO_SLOTS = 5   # r3.8（用户 2026-11-30“现在不再消耗token的情况下，币和票都可以放到5个吧，加大资金利用率”“标的的候选池也应该大一些”“你自行审查优化，按最优版本调整”“调整完之后直接上线”）
# 信号来源（2026-11-29 r2.5，用户定“直接去掉 LLM，你来优化 PA 的策略”）：
# 回放显示 LLM 的方向判断 ≈ EMA20 趋势、信心分与结果无关、胜率高估约 6 个百分点，
# 每天却要几千万 token。"off" = 不调用 LLM、不开新仓，只做防护；规则策略回测通过、
# 影子验证一致后再加 "rules"。改回 "llm" 即恢复原来的 LLM 下单（需用户批准，测试里锁着）。
SIGNAL_SOURCE = "rules"  # 2026-11-29 r2.6 用户定“不做影子模式，直接上线”
# 规则引擎影子模式（2026-11-29 r2.6，用户定“直接根据现有系统写策略”）：信号关闭时每个 PA 轮次
# 跑 brooks_rules（不调用模型、不花 token），把本来会下的单记进 rules_shadow.jsonl，不下单。
RULES_SHADOW = True     # "off" 时只记录；"rules" 时同样把每轮结论记进 rules_shadow.jsonl（供分析）
RULES_SHADOW_LOG = BASE / "rules_shadow.jsonl"
RULES_TIMEOUT_SEC = 240
# 规则单上线（r2.6）：突破单 = 价格突破 K1 高点 + 1 跳（做空：跌破 K1 低点 − 1 跳）才进场。
# 交易所的条件触发单还没接入，由周期每 5 分钟检查：已触发、且离入场价不超过 RULES_MAX_CHASE_R 倍风险，
# 就按市价进场（桥接 --force-market，止损/止盈按规则价位挂）；超过有效期没触发、或先打到止损位 → 作废。
RULES_MARGIN_FACTOR = 0.5     # 确认单（r3.7 起按风险定仓：系数 RISK_REF_FACTOR 对应 RISK_PER_TRADE_PCT，其他档按系数比例）
RULES_EARLY_MARGIN_FACTOR = 0.25   # 提前单（r2.7）：确认单的一半
RULES_FAST_MARGIN_FACTOR = 0.25    # 币 15m 独立单（r2.8）：止损窄、手续费占比高，仓位同提前单
RULES_TRIAL_MARGIN_FACTOR = 0.125  # r3.5 试仓（用户 2026-11-30“有允许小幅度试仓吗”“做成3.5”）：确认单的四分之一
RULES_TRIGGER_MINUTES = 30    # 15m 信号棒（币的提前单、股票的确认单）的有效期：两根 15m K 线
RULES_MAX_CHASE_R = 0.3       # 触发后价格已超出入场价 0.3 倍风险就不追
RULES_PENDING_FILE = BASE / "rules_pending.json"
RULE_TIER = "规则"
# r2.9（用户 2026-11-30 测试确认 CLI 支持）：规则突破单直接挂交易所条件触发单——价格到入场价才按市价成交，
# 同时附带止损（成交那一刻止损就在），止盈在成交后由防护按计划挂限价单。挂不上（护栏没过或下单失败）
# 时退回原来的“每轮检查、触发后市价执行”。改回 False 即全部走每轮检查。
RULES_USE_TRIGGER_ORDERS = True

# r3.0（用户 2026-11-30 定“r3.0 按你的意思修改”，手动打法见数据仓库 manual_trades/）：股票合约区间系统。
# 正股不交易的时段（交易日美东 20:00 到次日 04:00，提前收盘日从 17:00 起；周末和休市日全天），K 线走出区间
# （brooks_rules.decide_range）就在两头挂只做挂单的限价单（附带止损），拿着多单时上沿的空单照挂——到上沿时
# 多单止盈和空单开仓一起成交，就是用户的“空单成交就平掉多单”，往复。离正股盘前开始 60 分钟起不挂新单、
# 撤掉没成交的；最后 15 分钟平掉区间仓。美股正式时段照旧只跑股票顺势系统。
RANGE_ENABLED = True
RANGE_MARGIN_FACTOR = 0.25          # 确认单的一半，同提前单
RANGE_EDGE_TIER_WEIGHT = 0.5        # r3.23 真·两档：边缘档(更好价)加码 = 内档的这个比例（内档整仓 RANGE_MARGIN_FACTOR、边缘档半仓）
RANGE_MAX_SYMBOLS = 3               # 同时最多 3 个标的在做区间
RANGE_NO_NEW_BEFORE_MIN = 60        # 离正股开始交易（盘前 04:00）不到 60 分钟：不挂新单，撤掉没成交的
RANGE_FLAT_BEFORE_MIN = 15          # 不到 15 分钟：平掉区间仓（正股一开始交易，价格会向正股靠拢）
RANGE_UNDERLYING_START = (4, 0)     # 正股盘前开始（美东）
RANGE_UNDERLYING_END = (20, 0)      # 正股盘后结束（美东）
RANGE_UNDERLYING_END_EARLY = (17, 0)  # 提前收盘日（13:00 收盘）的盘后结束
RANGE_REPRICE_FRAC = 0.1            # 新算的挂单价与已挂的差超过区间高度的 10% 才撤了重挂
RANGE_COOLDOWN_HOURS = 2            # 该标的 2 小时内有亏损平仓（多半是真突破打了止损）就先不做
RANGE_TIMEFRAME = "5m"
RANGE_TIER_LABEL = "股-区间"
# r3.1（用户 2026-11-30 定“用户如果选择了一个标的自行操作，系统就不再做这个标的，直到用户不再操作”）：标的上有用户的
# 手动仓或手动挂单（不带 tag=CLI 的普通挂单、止盈止损、计划委托）就算用户在操作——两套系统都不在这个标的开新单，
# 已挂着的系统入场单（区间单、触发单）也撤掉；系统原有的仓照常由防护管到平仓。手动仓和手动挂单都没了之后，
# 再等 MANUAL_COOLDOWN_MIN 分钟才恢复（用户刚平仓可能马上又做）。
MANUAL_COOLDOWN_MIN = 30
# r3.2（用户 2026-11-30 定“币也是上限3个”，股票同样）：每个市场同一时间最多 MAX_SYMBOLS_PER_MARKET 个标的在做
# （顺势系统的待触发单 / 仓位 + 区间系统的挂单 / 仓位合计）；已经在做的不受影响，新标的要等有空位。
MAX_SYMBOLS_PER_MARKET = 5   # r3.8：3 → 5（同上）
SYSTEM_POS_INSTS = set()   # 本轮有系统仓的标的（manual_busy_insts 顺带算出来）
MANUAL_BUSY_FILE = BASE / "manual_busy.json"
MANUAL_BUSY = set()   # 本轮用户在手动操作的标的（main 在跑规则前算一次）
RANGE_REFRESH_TIMEOUT_MIN = 30     # 区间引擎 30 分钟没更新某个标的（比如引擎一直出错）就撤掉它的挂单（r3.1 审查修正）
# r3.25 额度抢占（撤旧换新，用户 2026-12-01 定——12-01 当晚额度 binding 实锤：log 11:57 总额度 462、已成交仅 6.47、
# 挂着没成交的旧区间单却预留 455，TRUMP/AVAX/ZEC 等更优新信号被"额度不够"挡掉 13 次）：某标的本轮要挂区间单、
# 但「动态额度 − 已预留（区间挂单 + 触发单）」不够时，撤掉别的标的上挂着没成交、挂够久的旧区间单，腾额度给新信号。
# r3.26（#5，GPT 执行审查）修正：r3.25 原判据「新单期望要比旧单高 ≥ 0.30R」在数学上不可达——区间单 TP1 在中线、
# rr≈1、毛期望峰值仅 ~0.25R（rr=1.5 处）、扣费更低，两张区间单的期望差永远到不了 0.30R，抢占从不触发（死功能）；
# 且原测试用了引擎造不出的 0.50R 给了假绿。改为（用户 2026-12-02 选"挂得久为主 + 埋点"）：
#   主判据 = 挂得久（≥ QUOTA_PREEMPT_MIN_AGE_MIN 分钟，避免 churn 和"刚要成交就被撤"的竞态）+ 额度在挤；
#   期望只作护栏 = 不撤"明显更优"的旧单（旧单期望 > 新单期望 + QUOTA_PREEMPT_MIN_EXP_GAP 才保护；GAP=0 即只要
#     新单不比旧单差就可换）；拿不到期望的旧单按"挂得久"处理（可撤）。挂得最久的先撤、同龄期望低的先撤、腾够就停。
# 并埋点：每对新旧候选记期望差 / 挂单时长 / 保证金（撤挂成本），供后续用真实数据把门槛调准。
# 只处理区间单 vs 区间单（reserved_margin 绝大部分是两头两档的区间挂单）；顺势触发单本版不在范围（占比小、撤单路径
# 是退回 poll 另一套，风险更高，留待后续）。为保守，判定 binding 时不减已成交仓的保证金（只在挂单本身占满额度时才动）。
QUOTA_PREEMPT_ENABLED = True
QUOTA_PREEMPT_MIN_AGE_MIN = 10
QUOTA_PREEMPT_MIN_EXP_GAP = 0.0   # 期望护栏余量（R）：旧单期望超过新单这么多才保护不撤；0 = 新单不差于旧单即可换
# r3.1（用户 2026-11-30 定“直接做到r3.1”）：币也跑区间系统——24 小时都跑（币没有休市，不用收尾平仓，仓位照常受
# 8 小时时间止损管）；同一套引擎、四分之一仓、最多 RANGE_MAX_SYMBOLS 个币。和币的顺势系统按 K 线状态分工：
# 同一个币同一时间只走一套——区间系统不碰有顺势单（含待触发的触发单）的币，顺势系统不登记区间系统在做的币。
RANGE_CRYPTO_ENABLED = True
RANGE_CRYPTO_TIER_LABEL = "币-区间"
RANGE_STATE_FILE = BASE / "range_state.json"
_SIDE_CN = {"long": "多", "short": "空"}
# r2.7（用户 2026-11-29 定“币和股票分开系统”）：两套规则参数。总额度 300 两边共用（用户选），熔断合计。
#   币：1H 结构定止损和目标（止损约 1%，手续费只占约 0.1R），15m 出现同向强信号棒可提前入场；
#       均衡档的 520 确认用 1H 自己的 MA5/MA20。
#   股票：日线 MA5/MA20（520 状态）定方向，美股时段内 15m Brooks 形态入场；
#       收盘前 1 小时不开新仓，收盘前 15 分钟平掉当天开的股票仓（不过夜，用户选）。
MARKET_RULES = {
    "crypto4h": {"label": "币4H", "name": "币 4H", "stance": "均衡", "timeframe": "4h", "early_timeframe": "1h",
                 "trend_timeframe": None, "confirm_minutes": 480, "early_minutes": 60},
    "crypto": {"label": "币", "name": "币 1H", "stance": "均衡", "timeframe": "1h", "early_timeframe": "15m",
               "trend_timeframe": None, "confirm_minutes": 120, "early_minutes": RULES_TRIGGER_MINUTES},
    # r2.8（用户 2026-11-30 定“符合条件的 15 分钟也可以下单”）：币另跑一套 15m 独立规则（同 r2.6，均衡档，
    # 520 用 15m 自己的均线）；记录里 Tier 为“币-15m”。同一标的 1H 有单时优先 1H（止损宽、手续费更划算）。
    "crypto15": {"label": "币", "name": "币 15m", "stance": "均衡", "timeframe": "15m",
                 "early_timeframe": None, "trend_timeframe": None, "confirm_minutes": RULES_TRIGGER_MINUTES,
                 "early_minutes": RULES_TRIGGER_MINUTES, "tier": "15m"},
    # r3.2：交易时段的股票系统，日线 520 用正股三年的日线（market_history，拉不到退回合约日线）——日线为主
    "stocks": {"label": "股", "name": "股票", "stance": "均衡", "timeframe": "15m", "early_timeframe": None,
               "trend_timeframe": "1d", "confirm_minutes": RULES_TRIGGER_MINUTES,
               "early_minutes": RULES_TRIGGER_MINUTES},
    # r3.2（用户 2026-11-30“股票合约在休市和交易日应该是不同的运行状态”“周末是否也可以考虑票做趋势”）：正股不交易的
    # 时段（周末、休市日、平日夜里），股票合约照币的做法跑 1H 顺势（+15m 提前单）和 15m 独立顺势；均线用合约自己周期的
    # （周末合约自己在走，正股日线不适用）；四分之一仓；离正股开始交易 1 小时起不开新仓、15 分钟前平掉（同区间系统）。
    # 同一标的同一时间只走一套（和区间系统互斥、1H 优先于 15m），只做一个方向。记录里 Tier 为“股休-确认”等。
    "stocks1h": {"label": "股休", "name": "股票休市 1H", "stance": "均衡", "timeframe": "1h", "early_timeframe": "15m",
                 "trend_timeframe": None, "confirm_minutes": 120, "early_minutes": RULES_TRIGGER_MINUTES,
                 "closed": True},
    "stocks15": {"label": "股休", "name": "股票休市 15m", "stance": "均衡", "timeframe": "15m",
                 "early_timeframe": None, "trend_timeframe": None, "confirm_minutes": RULES_TRIGGER_MINUTES,
                 "early_minutes": RULES_TRIGGER_MINUTES, "tier": "15m", "closed": True},
}
STOCK_CLOSED_TREND_ENABLED = True      # r3.2：正股休市时段的股票顺势系统
STOCK_CLOSED_MARGIN_FACTOR = 0.25      # 休市时段的股票顺势单一律四分之一仓（合约周末成交清淡）
HOURLY_OF = {"crypto": "crypto4h", "crypto15": "crypto", "stocks15": "stocks1h"}   # 低级别系统让给同一市场的高级别系统
STOCK_NO_NEW_BEFORE_CLOSE_MIN = 60     # 收盘前 60 分钟起股票不开新仓
STOCK_OPEN_BUFFER_MIN = 15             # r3.4（用户 2026-11-30“还要考虑竞价和开盘那一瞬间的波动”）：开盘后头 15 分钟不开新仓
STOCK_FLAT_BEFORE_CLOSE_MIN = 15       # 收盘前 15 分钟起平掉当天开的股票仓
STOCK_FLAT_RETRY_AFTER_CLOSE_MIN = 30  # 收盘后 30 分钟内继续重试（平仓失败时）

# 动态选标的（用户 2026-11-28 11:12 批准现在做；15:54 用户定只做股票/ETF 合约，不再考虑币，
# 选标只取股票组振幅前 2，共 2 个标的；为把 token 从约 ¥31/天降到约 ¥5/天）：
# 池子分股票组 / 币组，固定，每周复核一次。每天按 24h 振幅在股票组内排，取前 2。
# 币组只留防护/熔断口径：已有币持仓/挂单继续防护到平仓，不再入选开新仓。
# 每个名额额度 75，总额 200，每单多 40 / 空 20（对冲 60 ≤ 75 还能开）。
# r3.7 起：每标的上限取消，规则单 / 区间单按风险定仓位（RISK_PER_TRADE_PCT、MAX_TRADE_MARGIN），总额度 MAX_TOTAL_MARGIN 不变；
# 下面的 long_margin / short_margin 只给旧的模型信号路径（SIGNAL_SOURCE = "llm"，现已不用）和兜底用。
# 选上才开新仓；落选但有持仓/挂单的标的，防护（撤过期单、保护单对账、裸仓补保护）照常管。
POOL_STOCKS = [
    {"symbol": "SOXL", "inst": "SOXL-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "TQQQ", "inst": "TQQQ-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.1, "tick_sz": 0.01},
    {"symbol": "NVDA", "inst": "NVDA-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "TSLA", "inst": "TSLA-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "PLTR", "inst": "PLTR-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "MSTR", "inst": "MSTR-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "COIN", "inst": "COIN-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "QQQ", "inst": "QQQ-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
]
POOL_CRYPTO = [
    {"symbol": "ETH", "inst": "ETH-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 0.1, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "LINK", "inst": "LINK-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.1, "tick_sz": 0.001},
    {"symbol": "BTC", "inst": "BTC-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 0.01, "lot_sz": 0.01, "tick_sz": 0.1},
    {"symbol": "SOL", "inst": "SOL-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.01, "tick_sz": 0.01},
    {"symbol": "XRP", "inst": "XRP-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 100.0, "lot_sz": 0.01, "tick_sz": 0.0001},
    {"symbol": "AVAX", "inst": "AVAX-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1.0, "lot_sz": 0.1, "tick_sz": 0.001},
    {"symbol": "DOGE", "inst": "DOGE-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 1000.0, "lot_sz": 0.01, "tick_sz": 0.00001},
    {"symbol": "BNB", "inst": "BNB-USDT-SWAP",
     "long_margin": 100.0, "short_margin": 50.0,
     "ct_val": 0.01, "lot_sz": 1.0, "tick_sz": 0.01},
]
POOL = POOL_STOCKS + POOL_CRYPTO
POOL_BY_SYMBOL = {s["symbol"]: s for s in POOL}
# r3.8 候选池（用户 2026-11-30“现在不再消耗token的情况下，币和票都可以放到5个吧，加大资金利用率”“标的的候选池也应该大一些”“你自行审查优化，按最优版本调整”“调整完之后直接上线”）：
# 上面的核心池之外，从下面的候选里按交易所的合约信息和 24 小时成交额挑（universe.py；每 UNIVERSE_REFRESH_HOURS 小时刷新），
# 每个市场最多 POOL_MAX_PER_MARKET 个能开新仓。合约信息（面值、张数单位、价格精度、最大杠杆）用交易所的，不手写。
# 挑上过又被挑掉的标的留在池子里只防护、不开新仓（条目 active=False）。
# r4.0（用户 2026-12-02“改为核心池”）：下面的 EXTRA 列表不再用于挑新标的，只用于把之前筛进来、缓存里有合约信息的标的
# 留在池子里只防护（active=False）；新开仓只从上面 8+8 核心里挑。
EXTRA_STOCKS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "AVGO", "NFLX", "ORCL", "MU", "INTC", "TSM",
                "ARM", "SMCI", "SPY", "IWM", "HOOD", "CRCL", "MARA", "RIOT", "IREN", "GLXY", "BMNR", "SBET",
                "BABA", "UBER", "SHOP", "APP", "RDDT", "IONQ", "RKLB", "OKLO", "GME",
                # r3.13 候选池扩大（用户“更大候选池”，稳妥档：再补一批流动性好的大盘）
                "CRM", "ADBE", "QCOM", "TXN", "CSCO", "PYPL", "DIS", "BA", "PDD", "MRVL"]
EXTRA_CRYPTO = ["ADA", "LTC", "TRX", "SUI", "TON", "DOT", "BCH", "HYPE", "APT", "NEAR", "ARB", "OP",
                "UNI", "AAVE", "ENA", "ETC", "FIL", "WLD", "ONDO", "TRUMP", "WIF", "INJ", "TIA", "SEI",
                "LDO", "CRV", "TAO", "ICP", "ATOM", "HBAR", "XLM", "ZEC", "PENGU", "FARTCOIN", "VIRTUAL", "PUMP",
                # r3.13
                "POL", "SHIB", "PEPE", "BONK", "JUP", "PYTH", "RENDER", "FET", "MKR", "STX"]
POOL_MAX_PER_MARKET = 8  # r4.0：动态筛选关闭，固定 8+8 核心池，每市场可开新仓的标的上限就是 8（r3.8 定 16；r3.13 → 24 的扩池已废止）
UNIVERSE_PARAMS = {   # 候选的门槛：24 小时成交额（USDT）、上线天数、最低价格、交易所最大杠杆
    "stocks": {"max_pool": POOL_MAX_PER_MARKET, "min_turnover": 1_000_000.0, "min_days": 7, "min_price": 1.0, "min_lever": 10},
    "crypto": {"max_pool": POOL_MAX_PER_MARKET, "min_turnover": 20_000_000.0, "min_days": 30, "min_price": 0.01,
               "min_lever": 10},
}
UNIVERSE_REFRESH_HOURS = 6
UNIVERSE_RETRY_MIN = 30   # 拉取失败后 30 分钟内不再重拉
# 审查修正：路径可由环境变量 PA_UNIVERSE_FILE 指定——测试指到临时目录（在 VM 上跑测试时绝不能读到真实的缓存，否则
# 池子里多出候选、按核心池写的测试会挂，之后每次部署都过不了测试被回滚）
INSTRUMENTS_FILE = Path(os.environ.get("PA_UNIVERSE_FILE") or (BASE / "instruments_meta.json"))
# r3.13 动态额度账本（同样可用环境变量指到临时目录，测试不读 VM 的真实账本）：{bjdate, today_pnl, banked_pnl}
QUOTA_FILE = Path(os.environ.get("PA_QUOTA_FILE") or (BASE / "quota_ledger.json"))
_CORE_STOCKS = [dict(s) for s in POOL_STOCKS]
_CORE_CRYPTO = [dict(s) for s in POOL_CRYPTO]


def _apply_universe(cache):
    """把候选池缓存用到标的池：原地换内容（别的模块拿着的引用跟着变）。没有缓存时就是核心池。
    r4.0（用户 2026-12-02“改为核心池”）：动态筛选已关闭——缓存里的 active 名单只取核心 16 个，之前筛进来的
    标的（缓存里有合约信息、可能还有仓，如 ARB/ENA）仍留在池子里 active=False，只防护、不开新仓。"""
    import universe
    core_active = {"stocks": [s["symbol"] for s in _CORE_STOCKS], "crypto": [s["symbol"] for s in _CORE_CRYPTO]}
    frozen = dict(cache or {}, active=core_active)
    st, cr = universe.pools(frozen, _CORE_STOCKS, _CORE_CRYPTO, {"stocks": EXTRA_STOCKS, "crypto": EXTRA_CRYPTO})
    POOL_STOCKS[:] = st
    POOL_CRYPTO[:] = cr
    POOL[:] = POOL_STOCKS + POOL_CRYPTO
    POOL_BY_SYMBOL.clear()
    POOL_BY_SYMBOL.update({s["symbol"]: s for s in POOL})


def _active(pool):
    """这一轮能开新仓的标的（r3.8：候选池里被挑掉的只防护、不开新仓）。"""
    return [s for s in pool if s.get("active", True)]


def _entry_block_reason(inst, tier=None, *, range_entry=False):
    """当前配置是否仍允许这张入场单。旧计划和新的规则判定共用此检查。"""
    if not range_entry and brooks_rules.range_net_rr_profile_enabled():
        return "净赔率区间模式仅允许区间入场"
    if range_entry and brooks_rules.macro_trend_3r_profile_enabled():
        return "macro_trend_3r 模式已停用负期望区间单"
    if not any(s["inst"] == inst and s.get("active", True) for s in POOL):
        return "标的不在当前可开仓池中"
    if tier and tier.rsplit("-", 1)[-1] == "试仓":
        from brooks_rules import TRIAL_ENABLED
        if not TRIAL_ENABLED:
            return "试仓档已关闭"
    return None


SELECTION_FILE = Path(os.environ.get("PA_SELECTION_FILE") or (BASE / "selection.json"))   # P2-3（r3.24 审计）：可由 env 覆盖到临时目录，避免美股时段手动跑 test_us_session.py 改写线上当日选标缓存（与 INSTRUMENTS_FILE/QUOTA_FILE 一致）
MAX_SLOTS = 5  # r3.8：3 → 5（用户 2026-11-30“币和票都可以放到5个吧”；2026-11-29 01:05 定的 3 个，原 2 个）
# 相关组（2026-11-29 审查）：同组标的走势高度相关，选标时每组先只取 1 个（r3.8：不够名额再按振幅补同组的），
# 同一时间同组只做一个（_correlated_busy）。SOXL/TQQQ/NVDA/QQQ 等半导体与纳指、大盘指数一组，大型科技股一组，
# MSTR/COIN 等跟 BTC 走的一组；不在表里的标的各自成组。
CORRELATION_GROUPS = {
    "SOXL": "semis_nasdaq", "TQQQ": "semis_nasdaq", "NVDA": "semis_nasdaq", "QQQ": "semis_nasdaq",
    "MSTR": "btc_proxy", "COIN": "btc_proxy",
    # r3.8 候选
    "AMD": "semis_nasdaq", "AVGO": "semis_nasdaq", "MU": "semis_nasdaq", "INTC": "semis_nasdaq", "TSM": "semis_nasdaq",
    "ARM": "semis_nasdaq", "SMCI": "semis_nasdaq", "SPY": "semis_nasdaq",
    # r3.13 新增的半导体归同一组（同组每轮只做一个，避免同向重仓）
    "QCOM": "semis_nasdaq", "TXN": "semis_nasdaq", "MRVL": "semis_nasdaq",
    "AAPL": "big_tech", "MSFT": "big_tech", "AMZN": "big_tech", "GOOGL": "big_tech", "META": "big_tech",
    "NFLX": "big_tech", "ORCL": "big_tech",
    "HOOD": "btc_proxy", "CRCL": "btc_proxy", "MARA": "btc_proxy", "RIOT": "btc_proxy", "IREN": "btc_proxy",
    "GLXY": "btc_proxy", "BMNR": "btc_proxy", "SBET": "btc_proxy",
    # r3.16（用户 2026-12-01“标准收紧”）：币主流同组——BTC 崩盘时山寨 beta>1 齐跌、同向重仓叠加。BTC/ETH/SOL 归一组，
    # 同组同时最多 2 个（见 GROUP_MAX_CONCURRENT）；其余山寨暂不入组（要更严可扩）。
    "BTC": "crypto_majors", "ETH": "crypto_majors", "SOL": "crypto_majors",
}
# 同一相关组同时在做的上限：默认 1（同组只做一个）；crypto_majors 放到 2（用户“BTC/ETH/SOL 同向最多 2 个”）
GROUP_MAX_CONCURRENT = {"crypto_majors": 2}
DEFAULT_STOCK_PICKS = ["SOXL", "MSTR", "TSLA", "PLTR", "NVDA"]  # 拿不到行情时的兜底（前四个分属不同组；r3.8 加到 5 个）

sys.path.insert(0, str(BASE))
import trade_guard  # noqa: E402

try:   # r3.8：上次存下的候选池（没有就是核心池）
    import universe as _universe  # noqa: E402
    _apply_universe(_universe.load(INSTRUMENTS_FILE))
except Exception:
    pass


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _append_jsonl(path, row):
    """追加一行 JSON 记录（执行意图 / Tier 2b 影子单）。写失败只记日志，不影响交易流程。"""
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        log(f"记录写入失败（{path}）：{e}")


def run(cmd, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(BASE))


def ensure_okx_cli():
    """自愈：服务重启会清空全局 npm 包，okx CLI 丢了整轮就全失败。
    2026-11-28 05:15 就发生过一次（本轮首跑中断，重跑时三标的 PA 都因缺 okx 失败，
    手动 npm 重装后才恢复）。每轮开始先检查，缺失就地重装；装不回来就跳过本轮，
    下个 5 分钟周期再试。"""
    if shutil.which("okx"):
        return True
    log("okx CLI 缺失（服务重启清空了全局 npm 包），正在重装……")
    try:
        r = subprocess.run(["npm", "install", "-g", "@okx_ai/okx-trade-cli@1.5.2"],
                           capture_output=True, text=True, timeout=180)
    except Exception as e:
        log(f"okx CLI 重装异常：{e}")
        return False
    if shutil.which("okx"):
        log("okx CLI 已重装恢复。")
        return True
    log(f"okx CLI 重装失败：{(r.stderr or '')[-500:]}")
    return False


def _okx_profile() -> str:
    return os.environ.get("PA_OKX_PROFILE", "").strip() or "live"


def okx_json(*args):
    r = run(["okx", "--profile", _okx_profile(), "--json", *args], timeout=60)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {}


def positions(inst_id):
    """返回持仓列表。查询失败返回 None（调用方必须按未知处理，绝不可当成无仓位，
    否则已有仓位不加仓的护栏会被一次偶发查询失败绕过——与 2026-11-28 12:02 轮
    open_orders 静默失败导致重复下单同类问题）。"""
    # 注意：okx --json 返回裸 JSON 数组，不是 {"data": [...]}
    data = okx_json("account", "positions", "--instId", inst_id)
    if data is None or data == {}:
        return None  # okx_json 解析失败时返回 {}
    if isinstance(data, dict) and data.get("code") not in (None, "0"):
        return None  # OKX 返回错误码，不是空仓位
    rows = data if isinstance(data, list) else \
        (data.get("data") or [] if isinstance(data, dict) else [])
    out = []
    for e in rows:
        try:
            _pos = float(e.get("pos") or 0)
            if _pos <= 0:
                # 2026-11-28 复查 L5：零张数行（已平仓位）不计入，否则 used 会虚增。
                continue
            out.append({"posSide": e.get("posSide"), "pos": _pos,
                        "margin": float(e.get("margin") or 0),
                        "cTime": float(e.get("cTime") or 0) or None,
                        "avgPx": float(e.get("avgPx") or 0) or None})
        except (TypeError, ValueError):
            continue
    return out


def all_positions():
    """池内全部标的的持仓（每条带 inst）。r3.8 审查修正：一次查全账户再按池内标的过滤——原来每个标的查一次，
    候选池加大后每下一单要查几十次。查询失败返回 None（整体按未知处理）。"""
    data = okx_json("account", "positions")
    if data is None or data == {}:
        return None
    if isinstance(data, dict) and data.get("code") not in (None, "0"):
        return None
    rows = data if isinstance(data, list) else (data.get("data") or [] if isinstance(data, dict) else [])
    pool = {s["inst"] for s in POOL}
    out = []
    for e in rows:
        try:
            inst, _pos = e.get("instId"), float(e.get("pos") or 0)
            if inst not in pool or _pos <= 0:
                continue
            out.append({"inst": inst, "posSide": e.get("posSide"), "pos": _pos,   # r3.3：算总额度时要认是不是手动仓
                        "margin": float(e.get("margin") or 0),
                        "realized": float(e.get("realizedPnl") or 0),   # r3.10：这笔仓已实现的盈亏（分段平掉的部分）
                        "cTime": float(e.get("cTime") or 0) or None,
                        "avgPx": float(e.get("avgPx") or 0) or None})
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def _system_used_margin(all_pos):
    """系统占用的保证金（r3.3：用户的手动仓不占系统的总额度；认不出的按系统算）。"""
    return sum(p["margin"] for p in all_pos if not (p.get("inst") and _owner(p["inst"], p) == "manual"))


def beijing_today():
    """北京时间今天的日期（YYYY-MM-DD）与星期：进程时区在 exec（CST）与 cron（UTC）
    下不一致，直接按 UTC+8 算。"""
    t = time.gmtime(time.time() + 8 * 3600)
    return time.strftime("%Y-%m-%d", t), t.tm_wday


# 美股休市日与提前收盘日（2026-11-29 r2.3）：正股不交易时 OKX 的股票永续只有永续自己在成交，
# 流动性薄、没有正股的价格发现，和周末一样不开新仓。按 NYSE 官方日历，每年底补下一年
# （过了 US_CALENDAR_LAST_DATE 自动审查会提醒；没补时休市日会被当成普通交易日）。
US_MARKET_HOLIDAYS = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
US_EARLY_CLOSES = frozenset({"2026-11-27", "2026-12-24", "2027-11-26"})  # 美东 13:00 收盘
US_CALENDAR_LAST_DATE = "2027-12-31"


def in_us_session(now_utc=None):
    """美股常规时段门（用户 2026-11-28 17:25 定：只在美股时段开新仓，赚回 token 费）。
    以美东时间为准：周一至周五 09:30–16:00（EST/EDT，zoneinfo 自动处理夏令时）；
    休市日不开，提前收盘日到 13:00（2026-11-29 r2.3）。
    北京时间对应 22:30–05:00（冬令时）/ 21:30–04:00（夏令时）。
    时区数据不可用时返回 False（保守：不开新仓，只防护）。
    防护/熔断不受此门限制，全天照常。"""
    try:
        from zoneinfo import ZoneInfo
        now_et = (now_utc or datetime.now(timezone.utc)).astimezone(
            ZoneInfo("America/New_York"))
    except Exception:
        return False
    if now_et.weekday() >= 5:  # 周六、周日
        return False
    day = now_et.date().isoformat()
    if day in US_MARKET_HOLIDAYS:
        return False
    close = dtime(13, 0) if day in US_EARLY_CLOSES else dtime(16, 0)
    return dtime(9, 30) <= now_et.time() < close


def us_session_date(now_utc=None):
    """美东日期（YYYY-MM-DD）。一个美股常规时段从开盘到收盘都在同一个美东日期里，
    用作选标缓存的键（2026-11-29 r2.3）。时区数据不可用时退回北京日期。"""
    try:
        from zoneinfo import ZoneInfo
        return (now_utc or datetime.now(timezone.utc)).astimezone(
            ZoneInfo("America/New_York")).date().isoformat()
    except Exception:
        return beijing_today()[0]


def in_weekend_gap(now_utc=None):
    """周末缺口（用户 2026-11-28 20:07 定：周末只做 BTC、ETH）。
    美股周五收盘（16:00 ET）后 → 周一开盘（09:30 ET）前。
    含周六、周日全天，周五收盘后，周一开盘前。北京时间对应周六 05:00 → 周一 22:30。"""
    try:
        from zoneinfo import ZoneInfo
        now_et = (now_utc or datetime.now(timezone.utc)).astimezone(
            ZoneInfo("America/New_York"))
    except Exception:
        return False
    wd = now_et.weekday()
    t = now_et.time()
    if wd in (5, 6):  # 周六、周日
        return True
    if wd == 4 and t >= dtime(16, 0):  # 周五收盘后
        return True
    if wd == 0 and t < dtime(9, 30):  # 周一开盘前
        return True
    return False


def in_weekend_evening(now_utc=None):
    """周末晚间（用户 2026-11-29 01:10 定：周末白天不交易，只在晚间来；
    2026-11-29 01:11 用户纠正：晚间要到凌晨，不只到 24:00）。
    周末缺口内 + 北京时间 18:00–次日 05:00（18:00 起，到凌晨 05:00 收，
    与美股收盘 05:00 北京时间对齐）。北京时间用 Asia/Shanghai。
    晚间量大（用户 2026-11-28 23:39 观察：晚间量常超全天均量 2 倍），
    白天量小不开新仓；防护/熔断不受此门限制，全天照常。"""
    if not in_weekend_gap(now_utc):
        return False
    try:
        from zoneinfo import ZoneInfo
        now_bj = (now_utc or datetime.now(timezone.utc)).astimezone(
            ZoneInfo("Asia/Shanghai"))
    except Exception:
        return False
    # 晚间 = 18:00–次日 05:00：time >= 18:00 或 time < 05:00
    t = now_bj.time()
    return t >= dtime(18, 0) or t < dtime(5, 0)


def active_modes(now_utc=None):
    """本轮要跑的交易模式（2026-11-29 r2.2，用户选方案 A）：
    'stocks'：美股常规时段（股票/ETF 永续，盘后流动性薄、开盘跳空，不全天做）；
    'crypto'：CRYPTO_ALL_DAY=True 时全天 24 小时，否则沿用周末晚间时段。
    两个模式可以同时生效（美股时段里股票和币一起跑）；空列表表示只做防护。"""
    modes = []
    if in_us_session(now_utc):
        modes.append("stocks")
    if CRYPTO_ALL_DAY or in_weekend_evening(now_utc):
        modes.append("crypto")
    return modes


def trading_mode(now_utc=None):
    """主模式（日志与旧检查脚本用）：有 stocks 时为 'stocks'，否则 'crypto'，都没有为 'off'。
    实际要跑的模式见 active_modes()。"""
    modes = active_modes(now_utc)
    return modes[0] if modes else "off"


def fetch_amplitude(inst):
    """24h 振幅 = (high24h - low24h) / last。拿不到返回 None。"""
    try:
        d = okx_json("market", "ticker", inst)
        if isinstance(d, list):
            row = d[0] if d else {}
        elif isinstance(d, dict):
            rows = d.get("data") or []
            row = rows[0] if rows else {}
        else:
            row = {}
        high = float(row.get("high24h") or 0)
        low = float(row.get("low24h") or 0)
        last = float(row.get("last") or 0)
        if high > 0 and low > 0 and last > 0:
            return (high - low) / last
    except (TypeError, ValueError, IndexError, KeyError):
        pass
    return None


def rank_group(entries):
    """组内按 24h 振幅从大到小排，返回 [(symbol, amplitude)]。拿不到行情的排最后。"""
    scored = []
    for s in entries:
        amp = fetch_amplitude(s["inst"])
        scored.append((s["symbol"], amp if amp is not None else -1.0))
    scored.sort(key=lambda x: -x[1])
    return scored


def pick_uncorrelated(ranked, n):
    """按振幅从高到低取 n 个，同一相关组（CORRELATION_GROUPS）先只取排名最前的一个；不够 n 个时再按排名补同组的
    （r3.8：名额 5 个；同组同一时间仍只做一个，见 _correlated_busy）。"""
    picked, used = [], set()
    for name, _amp in ranked:
        if name not in POOL_BY_SYMBOL:
            continue
        grp = CORRELATION_GROUPS.get(name, name)
        if grp in used:
            continue
        picked.append(name)
        used.add(grp)
        if len(picked) >= n:
            break
    for name, _amp in ranked:
        if len(picked) >= n:
            break
        if name in POOL_BY_SYMBOL and name not in picked:
            picked.append(name)
    return picked


def refresh_universe(now=None):
    """r3.8：每 UNIVERSE_REFRESH_HOURS 小时从交易所拉一次合约列表和 24 小时行情（两次查询，公开数据），重挑候选池
    （universe.build），存 INSTRUMENTS_FILE 并用到标的池。拉不到或数据不对就沿用上次的（UNIVERSE_RETRY_MIN 分钟后再试）。
    返回这次有没有刷新。
    r4.0（用户 2026-12-02“改为核心池”）：动态筛选已关闭，本函数不再拉取、不再重挑，直接返回 False。"""
    log("[候选池] r4.0：动态筛选已关闭，固定 8+8 核心池，不刷新")
    return False
    import universe
    now = time.time() if now is None else now
    old = universe.load(INSTRUMENTS_FILE)
    if old.get("ts_ms") and now * 1000 - float(old["ts_ms"]) < UNIVERSE_REFRESH_HOURS * 3600_000:
        return False
    if old.get("try_ms") and now * 1000 - float(old["try_ms"]) < UNIVERSE_RETRY_MIN * 60_000:
        return False

    def _rows(d):
        return d if isinstance(d, list) else ((d.get("data") or []) if isinstance(d, dict) else [])

    rows = _rows(okx_json("market", "instruments", "--instType", "SWAP"))
    ticks = _rows(okx_json("market", "tickers", "SWAP"))
    core = {"stocks": [s["symbol"] for s in _CORE_STOCKS], "crypto": [s["symbol"] for s in _CORE_CRYPTO]}
    new, why = universe.build(rows, ticks, core, {"stocks": EXTRA_STOCKS, "crypto": EXTRA_CRYPTO},
                              UNIVERSE_PARAMS, now * 1000, old)
    if new is None:
        log(f"[候选池] {why}")
        try:
            universe.save(INSTRUMENTS_FILE, dict(old, try_ms=now * 1000))
        except Exception as e:
            log(f"[候选池] 写缓存失败：{e}")
        return False
    for s in _CORE_STOCKS + _CORE_CRYPTO:   # 核心池写死的合约信息和交易所的不一样：以交易所为准，记一笔
        m = new["meta"].get(s["inst"]) or {}
        diff = [f"{k} {s[k]} → {m[k]}" for k in ("ct_val", "lot_sz", "tick_sz")
                if m.get(k) and abs(float(m[k]) - float(s[k])) > 1e-12]
        if diff:
            log(f"[候选池] {s['symbol']} 交易所的合约信息和写死的不一样（以交易所为准）：{'，'.join(diff)}")
    universe.save(INSTRUMENTS_FILE, new)
    _apply_universe(new)
    for market, name in (("stocks", "股票"), ("crypto", "币")):
        act = new["active"][market]
        added = [x for x in act if x not in core[market]]
        log(f"[候选池] {name}能开新仓 {len(act)} 个；核心池之外按成交额加了：{added or '无'}")
    skipped = [f"{k}（{v}）" for k, v in new["why"].items()]
    if skipped:
        log("[候选池] 没挑上：" + "；".join(skipped[:40]))
    return True


def get_selection(mode="stocks"):
    """当日选标的：缓存一天（selection.json），每天北京时间 0 点后第一次跑时重排。
    股票/ETF 合约：股票组按振幅取前 MAX_SLOTS 个，同一相关组最多 1 个（2026-11-29 审查）。
    2026-11-29 r2.3：缓存按美东日期（一个交易时段一份），开盘后首轮重排、整个时段内不换。
    原来按北京日期，北京 0 点正好在美股盘中（开盘后 1.5 小时），每天都会盘中换一次票。
    币组不再参与选标，只留防护/熔断口径。返回 POOL 条目列表。
    mode='crypto'（周末缺口，用户 2026-11-28 20:07 定）：固定 BTC、ETH，不重排、不写缓存。"""
    if mode == "crypto":
        if CRYPTO_ROTATE:
            log(f"[选标] 币模式：防护基础 BTC、ETH、SOL；分析按 15m 波动从币池轮换（每轮最多 {CRYPTO_SLOTS} 个）")
        else:
            log("[选标] 币模式，固定 BTC、ETH、SOL")
        return [POOL_BY_SYMBOL[n] for n in ("BTC", "ETH", "SOL")]
    today, wday = beijing_today()
    weekend = wday >= 5
    # 2026-11-28 17:25 美股时段制：只在美股时段重排；时段外沿用缓存，不重排
    # （避免周末/盘外用清淡的永续振幅排出一份缓存，让开盘沿用它）。
    if not in_us_session():
        try:
            cached = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
            names = [n for n in cached.get("selected", []) if n in POOL_BY_SYMBOL]
            names = [n for n in names if n in {s["symbol"] for s in _active(POOL_STOCKS)}]   # r3.8
            if len(names) == MAX_SLOTS:
                log(f"[选标] 美股休市，沿用缓存：{names}")
                return [POOL_BY_SYMBOL[n] for n in names]
        except Exception:
            pass
        return [POOL_BY_SYMBOL[n] for n in DEFAULT_STOCK_PICKS[:MAX_SLOTS]]
    session = us_session_date()
    try:
        cached = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
        if cached.get("session") == session:
            names = [n for n in cached.get("selected", []) if n in POOL_BY_SYMBOL]
            names = [n for n in names if n in {s["symbol"] for s in _active(POOL_STOCKS)}]   # r3.8
            if len(names) == MAX_SLOTS:
                log(f"[选标] 沿用本交易时段已选：{names}（美东 {session}）")
                return [POOL_BY_SYMBOL[n] for n in names]
    except Exception:
        pass
    stock_rank = rank_group(_active(POOL_STOCKS))   # r3.8：只排能开新仓的
    picked = pick_uncorrelated(stock_rank, MAX_SLOTS)
    if len(picked) < MAX_SLOTS:
        try:
            cached = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
            picked = [n for n in cached.get("selected", [])
                      if n in {s["symbol"] for s in _active(POOL_STOCKS)}][:MAX_SLOTS]
        except Exception:
            picked = []
        if len(picked) < MAX_SLOTS:
            picked = DEFAULT_STOCK_PICKS[:MAX_SLOTS]
    log(f"[选标] 美东 {session} 首轮重排（北京 {today}）股票振幅："
        + ", ".join(f"{n} {a:.1%}" if a >= 0 else f"{n} ?" for n, a in stock_rank))
    log(f"[选标] 今日入选：{picked}")
    try:
        SELECTION_FILE.write_text(json.dumps(
            {"date": today, "session": session, "weekend": weekend, "selected": picked,
             "stock_rank": stock_rank},
            ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        log(f"[选标] 写缓存失败 {e}")
    return [POOL_BY_SYMBOL[n] for n in picked]


def _fallback_guard_insts():
    """查询失败时要防护的池内标的。r3.8 审查修正：候选池大了，不再整池——核心池、能开新仓的、系统记着仓 / 单的
    （被挑掉的候选只要系统在上面有记录也算）。"""
    insts = {s["inst"] for s in POOL if not s.get("extra") or s.get("active", True)}
    try:
        st = json.loads(Path(getattr(trade_guard, "STATE_FILE", BASE / "trade_state.json")).read_text(encoding="utf-8"))
        for sec in ("positions", "owned", "mixed", "plans", "manual_guard"):
            v = st.get(sec) if isinstance(st, dict) else None
            for k in (v if isinstance(v, (dict, list)) else []):
                insts.add(str(k.get("instId") if isinstance(k, dict) else k).split("|")[0])
    except Exception:
        pass
    try:
        insts |= set(_load_pending()) | {k for k, v in _load_range().items() if v.get("orders") or v.get("filled")}
    except Exception:
        pass
    return {i for i in insts if any(s["inst"] == i for s in POOL)}


def live_pool_insts():
    """有持仓、进行中挂单或生效中算法单的池内 instId（落选标的的防护也要靠它找出来）。
    任一查询失败时返回全部池内标的（宁可多防护，不可漏防护）——2026-11-28 复查 M1：
    okx_json 解析失败返回 {}，原来会被当成空列表，整轮丢防护。"""
    def _rows(d):
        if d == {}:
            return None  # 解析失败（CLI 报错时 stdout 为空）
        if isinstance(d, dict) and d.get("code") not in (None, "0"):
            return None  # OKX 返回错误码
        return d if isinstance(d, list) else (d.get("data") or [] if isinstance(d, dict) else [])
    insts = set()
    try:
        rows = _rows(okx_json("account", "positions"))
        if rows is None:
            raise ValueError("positions 查询失败")
        for e in rows:
            if float(e.get("pos") or 0) > 0 and e.get("instId"):
                insts.add(e["instId"])
    except Exception as e:
        log(f"[选标] 查持仓异常：{e}（本轮防护核心池、能开新仓的和系统记着的标的）")
        return _fallback_guard_insts()
    try:
        rows = _rows(okx_json("swap", "orders", "--state", "live"))
        if rows is None:
            raise ValueError("orders 查询失败")
        for e in rows:
            if e.get("instId"):
                insts.add(e["instId"])
    except Exception as e:
        log(f"[选标] 查挂单异常：{e}（本轮防护核心池、能开新仓的和系统记着的标的）")
        return _fallback_guard_insts()
    try:
        # 只有孤儿算法单、没有持仓也没有挂单的标的也要管（2026-11-28 复查：
        # XRP 空单平掉后 TP2 算法单还活着，防护集合里没有它，永远没人撤）。
        rows = _rows(okx_json("swap", "algo", "orders"))
        if rows is None:
            raise ValueError("algo 查询失败")
        for e in rows:
            if (e.get("state") or "effective") in ("effective", "live") and e.get("instId"):
                insts.add(e["instId"])
    except Exception as e:
        log(f"[选标] 查算法单异常：{e}（本轮防护核心池、能开新仓的和系统记着的标的）")
        return _fallback_guard_insts()
    return {i for i in insts if any(s["inst"] == i for s in POOL)}


def usdt_avail():
    # 注意：okx --json 返回裸 JSON 数组
    data = okx_json("account", "balance")
    rows = data if isinstance(data, list) else \
        (data.get("data", []) if isinstance(data, dict) else [])
    try:
        for d in rows:
            for det in d.get("details", []):
                if det.get("ccy") == "USDT":
                    return float(det.get("availBal") or 0)
    except (TypeError, ValueError):
        pass
    return 0.0


def bridge_check(dec_path, inst, sym, min_conf, long_margin, short_margin,
                 force_market=False):
    """桥接 dry-run 校验（outcome/信心/价格缺失都在这里拦），只校验不下单。
    force_market 时 dry-run 也走市价路径（打印市价单命令），与实盘一致。"""
    cmd = [sys.executable, "pa_agent_bridge_live_soxl.py", "--decision", str(dec_path),
           "--inst-id", inst, "--symbol", sym["symbol"],
           "--ct-val", str(sym["ct_val"]), "--lot-sz", str(sym["lot_sz"]),
           "--tick-sz", str(sym["tick_sz"]),
           "--min-confidence", str(min_conf),
           "--long-margin", str(long_margin),
           "--short-margin", str(short_margin)]
    if force_market:
        cmd.append("--force-market")
    r = run(cmd)
    return "校验通过" in r.stdout


def plan_risk_ok(dec, inst):
    """最小风险下限：PA 计划入场到止损低于 MIN_RISK_PCT 不做（2026-11-29 起为 0.3%），
    止盈连手续费都盖不住。缺失价格由桥接校验拦，这里不抢。"""
    try:
        entry = float(dec.get("entry_price"))
        sl = float(dec.get("stop_loss_price"))
    except (TypeError, ValueError):
        return True
    if not entry:
        return True
    if abs(entry - sl) / entry < MIN_RISK_PCT:
        log(f"[{inst}] 计划风险 {abs(entry - sl) / entry:.2%} 低于下限 "
            f"{MIN_RISK_PCT:.2%}，止盈连手续费都盖不住，不做。")
        return False
    return True


def load_latest_record(sym):
    """读本标的最新一轮 PA record（阶段一诊断 + 下一周期预期）。
    找不到或超过 10 分钟就返回 None（不用过期数据做预期单）。"""
    rec_dir = BASE / f"headless_out_{sym['symbol'].lower()}_live" / "records" / "pending"
    try:
        files = [p for p in rec_dir.glob("*.json") if p.is_file()]
        if not files:
            return None
        latest = max(files, key=lambda p: p.stat().st_mtime)
        if time.time() - latest.stat().st_mtime > 600:
            return None
        d = json.loads(latest.read_text(encoding="utf-8"))
        return d.get("stage1_diagnosis") or {}, d.get("stage2_decision") or {}
    except Exception:
        return None


def _primary_direction(stage1):
    tc = (stage1 or {}).get("trend_context") or {}
    return str(tc.get("primary_direction") or (stage1 or {}).get("direction") or "").lower()


def expectation_agrees(stage1, s2dec, is_long):
    """Tier 2 的“不反着开”检查：下一周期方向与主方向都不反对计划。
    （2026-11-28 16:52 用户定：中性放行，只拦反向——中性不是反对，原来的
    “必须同向”比“别反着开”收得太紧，16:39 的 MSTR 做空就被中性预期拦住了。）"""
    ncp = (s2dec or {}).get("next_cycle_prediction") or {}
    ncp_dir = str(ncp.get("direction") or "").lower()
    want = "bullish" if is_long else "bearish"
    opp = "bearish" if is_long else "bullish"
    if ncp_dir == opp:
        return False, f"下一周期预期方向 {ncp_dir} 与计划方向反向"
    primary = _primary_direction(stage1)
    if primary not in (want, "neutral", ""):
        return False, f"主方向 {primary} 与计划方向反向"
    return True, f"预期不反对（下一周期 {ncp_dir or '未知'}，主方向 {primary or '未知'}）"


_TREND_CACHE = {}  # inst -> (time.time(), ('up'/'down'/None, 偏离比例|None))，15 分钟内复用

TREND_VETO_DIST = 0.005  # 趋势过滤只拦强逆势：逆势且现价离 1H 均线 >0.5% 才否决


def trend_state(inst):
    """1H 趋势状态（用户 2026-11-28 20:10 批准的趋势确认过滤；2026-11-28 20:17 用户
    定门槛不要太高，改成只拦强逆势）：
    取 1H K 线算 50 周期均线，返回 (方向, 现价偏离均线的比例)。
    方向：现价在均线上为 'up'，下为 'down'；取不到数据返回 (None, None)。
    偏离比例 = (现价 - 均线) / 均线，正数表示在均线上方。
    同一标的 15 分钟内复用结果，不重复拉数据。
    用 1H 而不用日线：15 分钟入场、持仓几小时，1H 是相关的高周期；日线太慢，
    会否掉 1H 级别里有效的小趋势交易。"""
    now = time.time()
    hit = _TREND_CACHE.get(inst)
    if hit and now - hit[0] < 900:
        return hit[1]
    state = (None, None)
    try:
        d = okx_json("market", "candles", inst, "--bar", "1H", "--limit", "60")
        rows = d if isinstance(d, list) else (d.get("data") or [])
        closes = [float(r[4]) for r in rows if len(r) > 4]
        closes = closes[:50]  # OKX 最新在前，取最近 50 根
        if len(closes) >= 50:
            sma = sum(closes) / len(closes)
            dist = (closes[0] - sma) / sma
            state = ("up" if dist > 0 else "down", dist)
    except Exception:
        state = (None, None)
    _TREND_CACHE[inst] = (now, state)
    return state


def trend_allows(trend, dist, is_long):
    """趋势确认（只拦强逆势）：顺势放行；逆势时，现价离 1H 均线不到 0.5% 不拦
    （震荡里均线附近的信号照常做），离得远才拦（强趋势里不逆着开）。
    取不到趋势时不确认（保守跳过）。对冲单也适用——对冲本质也是方向性下单，
    逆势对冲同样是低质量交易；已有仓位的保护靠止损/止盈/保本/时间止损，不靠对冲。"""
    if trend is None:
        return False, "1H 趋势取不到数据"
    want = "up" if is_long else "down"
    if trend == want:
        return True, f"1H 趋势 {trend}，与方向一致"
    if dist is not None and abs(dist) <= TREND_VETO_DIST:
        return True, f"1H 趋势 {trend} 与方向相反，但现价离均线仅 {abs(dist):.2%}，不拦"
    return False, (f"1H 趋势 {trend} 与{'做多' if is_long else '做空'}方向相反，"
                   f"现价离均线 {abs(dist):.2%}") if dist is not None else \
        f"1H 趋势 {trend} 与{'做多' if is_long else '做空'}方向相反"


_ATR_CACHE = {}  # inst -> (time.time(), ATR 占现价比例|None)，周期内复用


def atr_pct(inst, period=14, limit=30):
    """15m ATR 占现价的比例（波动率；用户 2026-11-28 20:45 定按波动率调杠杆）。
    取 15m K 线算 14 周期 ATR，OKX 最新在前，倒过来按时间正序算。
    取不到数据返回 None。周期内复用（与 trend_state 的缓存同理）。"""
    now = time.time()
    hit = _ATR_CACHE.get(inst)
    if hit and now - hit[0] < 900:
        return hit[1]
    val = None
    try:
        d = okx_json("market", "candles", inst, "--bar", "15m", "--limit", str(limit))
        rows = d if isinstance(d, list) else (d.get("data") or [])
        rows = list(reversed(rows))  # 正序：旧 -> 新
        if len(rows) >= period + 1:
            trs = []
            for i in range(1, len(rows)):
                h = float(rows[i][2]); l = float(rows[i][3]); pc = float(rows[i - 1][4])
                trs.append(max(h - l, abs(h - pc), abs(l - pc)))
            atr = sum(trs[-period:]) / period
            last_close = float(rows[-1][4])
            if last_close > 0:
                val = atr / last_close
    except Exception:
        val = None
    _ATR_CACHE[inst] = (now, val)
    return val


def lev_multiplier(is_long, trend_dist, atr_pct_v, stop_dist):
    """杠杆倍数因子（用户 2026-11-28 20:45：按趋势强弱和波动率调杠杆，上限 50x）：
    趋势因子 × 波动因子，各 0.8–1.2，合计 0.64–1.44；缺数据时该因子为 1.0。
    趋势（1H 均线偏离 trend_dist，正=价在均线上）：顺势且偏离 >1%（强趋势）×1.2；
    顺势偏离 0.5–1% ×1.0；顺势偏离 ≤0.5%（弱趋势/震荡）×0.9；逆势（已过趋势否决，
    即偏离 ≤0.5%）×0.8。
    波动（止损距离 / ATR）：止损 <1 个 ATR（止损在正常噪音内）×0.8；
    止损 1–2 个 ATR ×1.0；止损 ≥2 个 ATR（止损在噪音外）×1.2。"""
    if trend_dist is None:
        tf = 1.0
    else:
        aligned = (trend_dist > 0) if is_long else (trend_dist < 0)
        ad = abs(trend_dist)
        if aligned:
            tf = 1.2 if ad > 0.01 else (1.0 if ad > 0.005 else 0.9)
        else:
            tf = 0.8
    if atr_pct_v is None or atr_pct_v <= 0 or stop_dist is None or stop_dist <= 0:
        vf = 1.0
    else:
        ratio = stop_dist / atr_pct_v
        vf = 0.8 if ratio < 1.0 else (1.2 if ratio >= 2.0 else 1.0)
    return tf * vf


def next_bar_agrees(nbp, is_long):
    """Tier 2 的下根 K 线确认（用户 2026-11-28 20:27 定“用上”）：
    下根 K 线方向与计划反向才拦，中性/不可预测/取不到都放行——
    只拦反向，不抬门槛（同 16:52 预期检查的逻辑）。
    只用于 Tier 2a/2b（信心较低的预期单）；Tier 1 信心已够高，不再加这一道。"""
    if not isinstance(nbp, dict):
        return True, "无下根 K 线预期，放行"
    if nbp.get("unpredictable"):
        return True, "下根 K 线不可预测，放行"
    d = str(nbp.get("direction") or "").lower()
    if d in ("", "neutral"):
        return True, f"下根 K 线 {d or '未知'}，不反对"
    want = "bullish" if is_long else "bearish"
    opp = "bearish" if is_long else "bullish"
    if d == opp:
        probs = nbp.get("probabilities") or {}
        return False, f"下根 K 线预期 {d}（概率 {probs.get(opp, '?')}%）与计划方向反向"
    return True, f"下根 K 线 {d}，与方向一致"


def _is_hedge_order(inst, is_long):
    """判断这单是否会是市价对冲单（已有反向仓位）。
    用户 2026-11-28 21:08 定：限价单豁免下根 K 线否决，只拦市价单——
    限价单等的就是回踩，下一根逆着走正是成交机制；市价单立刻进场，逆势才是坏信号。
    查不到仓位时返回 True（保守：按市价算，下根 K 线否决照常拦；反正
    guards_and_execute 查不到仓位也会跳过本轮，不影响）。"""
    opp = "short" if is_long else "long"
    pos = positions(inst)
    if pos is None:
        return True
    return any(p["posSide"] == opp and p["pos"] > 0 for p in pos)


def round_tick(px, tick, up):
    """按 tick 取整（浮点误差用 1e-9 兜住），再按 tick 的小数位修掉二进制噪声，
    否则 0.1 tick 会算出 59689.200000000004 这种 OKX 不认的价格。"""
    import math
    if tick <= 0:
        return px
    q = px / tick
    v = (math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)) * tick
    decimals = max(0, -int(math.floor(math.log10(tick)))) if tick < 1 else 0
    return round(v, decimals)


def _parse_level(x):
    """支撑/阻力位解析：PA 有时会给区间串如 '59689.2-59545.8'，取近端（第一个数）；
    实在解析不了的跳过该档。"""
    try:
        return float(x)
    except (TypeError, ValueError):
        try:
            return float(str(x).split("-")[0])
        except (TypeError, ValueError, IndexError):
            return None


def build_tier2b_plan(sym, stage1, s2dec, live_px):
    """无计划时按预期 + 阶段一支撑阻力构造限价单。
    返回 (decision_dict, ok_reason) 或 (None, skip_reason)。"""
    ncp = (s2dec or {}).get("next_cycle_prediction") or {}
    ncp_dir = str(ncp.get("direction") or "").lower()
    if ncp_dir not in ("bullish", "bearish"):
        return None, f"下一周期预期方向 {ncp_dir or '缺失'} 为中性，不做预期单"
    is_long = ncp_dir == "bullish"
    primary = _primary_direction(stage1)
    if primary not in (ncp_dir, "neutral", ""):
        return None, f"主方向 {primary} 与预期 {ncp_dir} 反向，不做"
    if not live_px:
        return None, "拿不到实时价"
    # 位置带统一 0.5%（用户 2026-11-28 11:49 全放宽，从分标的放回 0.5%）
    max_dist = TIER2B_MAX_DIST
    tick = sym["tick_sz"]
    try:
        raw = stage1.get("support_levels") if is_long else stage1.get("resistance_levels")
        levels = sorted({v for v in (_parse_level(x) for x in (raw or [])) if v is not None},
                        reverse=is_long)
    except (TypeError, ValueError):
        return None, "支撑/阻力位解析失败"
    if not levels:
        return None, "无支撑/阻力位"
    if is_long:
        below = [x for x in levels if x <= live_px]
        if not below:
            return None, "现价已跌破全部支撑位"
        entry = below[0]
        if (live_px - entry) / live_px > max_dist:
            return None, f"现价 {live_px} 离最近支撑 {entry} 超过 {max_dist:.2%}，中间位置不追"
        nxt = [x for x in levels if x < entry]
        sl = (nxt[0] if nxt else entry * 0.99)
        sl = max(sl, entry * 0.98)  # 风险不超入场价 2%
        entry_r = round_tick(entry, tick, up=False)
        sl_r = round_tick(sl, tick, up=False)
        risk = entry_r - sl_r
        if risk <= 0:
            return None, "取整后止损与入场重合"
        tp1 = round_tick(entry_r + 2 * risk, tick, up=False)
        tp2 = round_tick(entry_r + 3 * risk, tick, up=False)
    else:
        above = [x for x in levels if x >= live_px]
        if not above:
            return None, "现价已突破全部阻力位"
        entry = above[0]
        if (entry - live_px) / live_px > max_dist:
            return None, f"现价 {live_px} 离最近阻力 {entry} 超过 {max_dist:.2%}，中间位置不追"
        nxt = [x for x in levels if x > entry]
        sl = (nxt[0] if nxt else entry * 1.01)
        sl = min(sl, entry * 1.02)  # 风险不超入场价 2%
        entry_r = round_tick(entry, tick, up=True)
        sl_r = round_tick(sl, tick, up=True)
        risk = sl_r - entry_r
        if risk <= 0:
            return None, "取整后止损与入场重合"
        tp1 = round_tick(entry_r - 2 * risk, tick, up=True)
        tp2 = round_tick(entry_r - 3 * risk, tick, up=True)
    # 最小风险下限（2026-11-28 13:40 优化）：风险太小连手续费都盖不住，不构造。
    if risk / entry_r < MIN_RISK_PCT:
        return None, (f"风险 {risk / entry_r:.2%} 低于下限 {MIN_RISK_PCT:.2%}，"
                      f"止盈连手续费都盖不住，不做")
    dec = {
        "symbol": sym["symbol"],
        "stage2_terminal": {"outcome": "trade", "node_id": "tier2b",
                            "label": "预期单（下一周期方向+支撑阻力）"},
        "stage2_decision": {
            "order_direction": "做多" if is_long else "做空",
            "order_type": "限价单",
            "entry_price": entry_r,
            "stop_loss_price": sl_r,
            "take_profit_price": tp1,
            "take_profit_price_2": tp2,
            "trade_confidence": TIER2B_SYNTH_CONFIDENCE,
        },
    }
    return dec, (f"预期单：{'做多' if is_long else '做空'} 限价 {entry_r} "
                 f"止损 {sl_r} TP1 {tp1} TP2 {tp2}（风险 {round(risk, 4)}）")


def total_margin():
    """r3.13 当前动态总额度（USDT）。refresh_quota 每轮按「基础 MAX_TOTAL_MARGIN + 累计已实现系统单净盈亏」更新
    _DYN_TOTAL_MARGIN；没刷新过就是基础额度。手动仓不占这个额度。"""
    return _DYN_TOTAL_MARGIN


def day_risk_limit():
    """r3.13 当前每日风险上限（USDT）= 动态总额度 × 基础比例（MAX_DAY_RISK_USDT / MAX_TOTAL_MARGIN = 90/500 = 0.18）。"""
    if brooks_rules.macro_trend_3r_profile_enabled():
        return round(total_margin() * 0.03, 4)   # macro_trend_3r：每日最大风险收敛至总额度 3%（3R 熔断）
    return _DYN_DAY_RISK


def _bj_date_str(now=None):
    """北京时间（固定 +8，中国无夏令时）的日期 YYYY-MM-DD；和 trade_guard.daily_realized_pnl 的「今天」口径一致。"""
    cst = timezone(timedelta(hours=8))
    t = datetime.now(cst) if now is None else datetime.fromtimestamp(now, cst)
    return t.strftime("%Y-%m-%d")


def _system_pnl_today(inst_ids, now=None):
    """今天（北京时间）系统自己开的已平仓位的已实现净盈亏（USDT，signed，赚为正；OKX realizedPnl 已含手续费 / 资金费 /
    强平罚金）。优先用熔断检查刚查到的缓存（10 分钟内、且缓存那一刻和 now 是同一个北京日），没有再现查一次。
    审查修正（Bug A）：午夜刚过的头约 10 分钟，缓存里还是上一个北京日的累计；不按日校验就会把昨天的盈亏当成今天、
    和账本归集的那份重复计入，把额度放大。查不到返回 None（不猜 0）。"""
    try:
        last = getattr(trade_guard, "_LAST_SYSTEM_PNL", None)
        if (last and last[0] is not None and time.time() - float(last[1]) < 600
                and _bj_date_str(float(last[1])) == _bj_date_str(now)):
            return float(last[0])
        return trade_guard.daily_realized_pnl(list(inst_ids))
    except Exception:
        return None


def refresh_quota(inst_ids, now=None):
    """r3.13（用户“如果有盈利，是否盈利部分可以加到总额度里”，选“盈加亏减、封顶 1000”）：动态总额度 =
    clamp(基础 MAX_TOTAL_MARGIN + 累计已实现系统单净盈亏, QUOTA_FLOOR, QUOTA_CAP)。累计 = 账本里过去各天之和
    （跨北京日时把上一天最后看到的今日数归集一次） + 今天的实时数；查不到今天的数就沿用账本里的，不乱动。每日风险上限
    按同比例跟着走，并同步到 trade_guard.DAILY_LOSS_LIMIT（熔断线）。只改 _DYN_* 和账本文件，不碰锁定的基础常量。"""
    global _DYN_TOTAL_MARGIN, _DYN_DAY_RISK
    today = _bj_date_str(now)
    try:
        led = json.loads(QUOTA_FILE.read_text(encoding="utf-8"))
        led = led if isinstance(led, dict) else {}
    except Exception:
        led = {}
    banked = _num(led.get("banked_pnl")) or 0.0
    stored_today = _num(led.get("today_pnl")) or 0.0
    if led.get("bjdate") and led.get("bjdate") != today:   # 跨天：把上一天最后看到的今日数归集进往日累计（只归一次）
        banked += stored_today
        stored_today = 0.0
    tp = _system_pnl_today(inst_ids, now)   # 审查修正（Bug A）：传 now，缓存按北京日校验，午夜不把昨天当今天
    today_pnl = tp if tp is not None else stored_today
    cumulative = banked + today_pnl
    quota = min(QUOTA_CAP, max(QUOTA_FLOOR, MAX_TOTAL_MARGIN + cumulative))
    _DYN_TOTAL_MARGIN = round(quota, 2)
    if quota <= MAX_TOTAL_MARGIN:
        day_risk = quota * MAX_DAY_RISK_USDT / MAX_TOTAL_MARGIN   # 回撤：等比例降（额度降、风险也降）
    else:   # r3.16：盈利加额度，但日上限增速放缓——只有超过基础 500 的部分按 QUOTA_EXCESS_RISK_RATIO（0.10）增长
        day_risk = MAX_DAY_RISK_USDT + (quota - MAX_TOTAL_MARGIN) * QUOTA_EXCESS_RISK_RATIO
    _DYN_DAY_RISK = round(day_risk, 2)
    try:
        trade_guard.DAILY_LOSS_LIMIT = _DYN_DAY_RISK   # 熔断线按动态额度比例走（亏损天更严、盈利天更松）
    except Exception:
        pass
    try:   # 账本：即使今天查不到数，也更新好日期 / 往日累计，避免下轮重复归集
        QUOTA_FILE.write_text(json.dumps({"bjdate": today, "today_pnl": round(today_pnl, 6),
                                          "banked_pnl": round(banked, 6)}, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    except Exception:
        pass
    log(f"[额度] 总额度 {_DYN_TOTAL_MARGIN:g}（基础 {MAX_TOTAL_MARGIN:g} + 累计系统净盈亏 {cumulative:+.2f}："
        f"往日 {banked:+.2f} + 今日 {today_pnl:+.2f}；地板 {QUOTA_FLOOR:g} 顶 {QUOTA_CAP:g}"
        + ("" if tp is not None else "；今天查不到盈亏，沿用账本")
        + f"）；每单最多亏 {_DYN_TOTAL_MARGIN * RISK_PER_TRADE_PCT:.1f}、每日上限 {_DYN_DAY_RISK:g}")
    return _DYN_TOTAL_MARGIN


def risk_usdt_for(factor):
    """r3.7：这一档打到止损（含成本）最多亏多少 USDT = 总额度 × RISK_PER_TRADE_PCT × 档位系数 / RISK_REF_FACTOR。
    r3.13：总额度用动态的 total_margin()。"""
    if brooks_rules.macro_trend_3r_profile_enabled():
        return total_margin() * 0.01   # macro_trend_3r：每单等权 1.0% 风险定仓（分散最多 5 仓）
    return total_margin() * RISK_PER_TRADE_PCT * float(factor) / RISK_REF_FACTOR


def risk_margin(dec, is_long, factor, lev_mult=1.0, max_lever=None):
    """r3.7 按风险定仓位的估算（按计划价）：(保证金, 杠杆, 能亏的钱, 止损距离)。保证金 = 能亏的钱 ÷ (杠杆 × (止损距离 +
    亏损侧成本))，不超过 MAX_TRADE_MARGIN；公式和杠杆都用桥接的（risk_sized_margin、dynamic_leverage）。
    实际下单时桥接按它自己的价格和杠杆重算（审查修正），这里的数只用来记日志、估占用。算不出返回 None。"""
    from pa_agent_bridge_live_soxl import cost_loss_of, dynamic_leverage, risk_sized_margin
    try:
        entry, stop, f = float(dec.get("entry_price")), float(dec.get("stop_loss_price")), float(factor)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in (entry, stop, f)) or entry <= 0 or f <= 0:
        return None
    if (stop >= entry) if is_long else (stop <= entry):
        return None
    if brooks_rules.macro_trend_3r_profile_enabled():
        max_lever = min(int(max_lever or 20), 20)   # macro_trend_3r：单仓最高 20 倍杠杆封顶（与用户手动单上限一致）
    lev = int(dynamic_leverage(is_long, entry, stop, dec.get("trade_confidence"), mult=lev_mult, max_lever=max_lever))
    risk = risk_usdt_for(f)
    m = risk_sized_margin(is_long, entry, entry, stop, lev, risk, MAX_TRADE_MARGIN, cost_loss_of(dec))
    if not m or m <= 0:
        return None
    return round(m, 4), lev, risk, abs(entry - stop) / entry


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _today_loss():
    """今天系统单已经亏了多少（USDT，正数；赚了算 0）。优先用本轮熔断检查刚查到的（10 分钟内），没有再查一次。
    r3.10 审查修正：查不到返回 None——调用方这单不做（不按 0 算，否则“每天上限”会忘掉已经亏的）。"""
    try:
        last = getattr(trade_guard, "_LAST_SYSTEM_PNL", None)
        if last and last[0] is not None and time.time() - float(last[1]) < 600:
            pnl = last[0]
        else:
            pnl = trade_guard.daily_realized_pnl([s["inst"] for s in POOL])
    except Exception:
        return None
    return None if pnl is None else max(0.0, -float(pnl))


def _open_risk_usdt(all_pos, exclude_range_client=None):
    """r3.10：系统所有在做的单打到止损（含成本）一共还会亏多少（USDT）。
    系统仓按记录里的当前止损（挪到保本 / 锁利以后只剩成本）；还没成交的触发单、区间挂单按下单时记的风险；
    对不上记录的系统仓、没记风险的挂单按一单确认单 / 区间单的风险算（宁多不少）。手动仓不算。"""
    from pa_agent_bridge_live_soxl import DEFAULT_COST_LOSS_PCT
    try:
        st = json.loads(Path(getattr(trade_guard, "STATE_FILE", BASE / "trade_state.json")).read_text(encoding="utf-8"))
        recs = st.get("positions") if isinstance(st, dict) else None
        recs = recs if isinstance(recs, dict) else {}
    except Exception:
        recs = {}
    full = risk_usdt_for(RISK_REF_FACTOR)
    total = 0.0
    for p in all_pos or []:
        inst = p.get("inst")
        if not inst or _owner(inst, p) == "manual":
            continue
        sym = next((s for s in POOL if s["inst"] == inst), None)
        rec = recs.get(f"{inst}|{p.get('posSide')}") or {}
        # 审查修正：记录要是这笔仓的（同 trade_guard._rec_for：记了开仓时间按开仓时间认，没记的按入场价 2% 内认），
        # 上一笔仓保本 / 锁利后留下的记录不能套到新仓上
        rc, pc = _num(rec.get("ctime")), _num(p.get("cTime"))
        e0, avg = _num(rec.get("entry")), _num(p.get("avgPx"))
        if (rc and pc and abs(rc - pc) > 5000) or (not (rc and pc) and e0 and avg and abs(e0 - avg) / avg > 0.02):
            rec = {}
        # 审查修正：这笔仓已经由内段止损实现的亏损（仓还没平完，平仓记录里不一定有）也算上
        total += max(0.0, -(_num(p.get("realized")) or 0.0))
        ct, sl = _num((sym or {}).get("ct_val")), _num(rec.get("sl"))
        entry = _num(p.get("avgPx")) or _num(rec.get("entry"))
        if not (ct and sl and entry and p.get("pos")):
            total += full
            continue
        adverse = (entry - sl) if p.get("posSide") == "long" else (sl - entry)
        total += float(p["pos"]) * ct * (max(adverse, 0.0) + DEFAULT_COST_LOSS_PCT * entry)
    for v in _load_pending().values():
        if (_has_trigger(v) or v.get("market_client_id")) and not (
                exclude_range_client and exclude_range_client in (v.get("trigger_client_id"), v.get("market_client_id"))):
            total += _num(v.get("risk")) or full
    for v in _load_range().values():
        for lst in (v.get("orders") or {}).values():   # r3.23：每边 orders 是各档的 list
            for o in lst:
                if exclude_range_client and o.get("client_id") == exclude_range_client:
                    continue  # current prewritten intent will be charged by the new-order guard itself
                total += _num(o.get("risk")) or risk_usdt_for(RANGE_MARGIN_FACTOR)
    return round(total, 4)


def guards_and_execute(sym, dec, dec_path, long_margin, short_margin, tier,
                       force_market=False, allow_same_dir_residual=False,
                       trigger_entry=False, reserved_margin=0.0, range_entry=False, risk_factor=None,
                       rule_market=False):
    """仓位与额度护栏 + 桥接实盘执行。dec 用于判断方向。
    force_market 参数保留（桥接支持市价执行），但周期目前不用——
    用户 2026-11-28 11:46 定回限价单等回踩，Tier 1/2a 一律限价。
    例外（2026-11-28 13:40 优化）：对冲单改市价执行——反向仓位存在时，
    本单是给已有仓位买保险，等回踩的限价对冲在趋势里永远成交不了；
    市价对冲的保护单按成交价重算（--recompute-protection），不沿用计划价位。
    allow_same_dir_residual（2026-11-28 复查 L1）：只由 Tier 1 反向平仓后传 True——
    平掉对冲腿后，同向残仓小于计划量时允许补一单到计划量，否则平完旧仓新单被
    “不加仓”拦住，方向上只剩残仓。额度检查仍按残仓保证金 + 新单算，不放宽。"""
    inst = sym["inst"]
    blocked = _entry_block_reason(inst, tier, range_entry=range_entry)
    if not blocked and range_entry and brooks_rules.range_net_rr_profile_enabled():
        side = {"做多": "long", "long": "long", "做空": "short", "short": "short"}.get(dec.get("order_direction"))
        if not dec.get("structure_id") or dec.get("entry_profile") != "range_net_rr":
            blocked = "区间单缺少已验证的结构计划"
        else:
            valid, reason = brooks_rules.range_plan_meets_net_rr(side, dec)
            if not valid:
                blocked = reason
    if blocked:
        log(f"[{inst}] {tier}：{blocked}，不开新仓。")
        return
    if isinstance(_load_range(), _DegradedRangeState):
        log(f"[{inst}] {tier}：区间订单状态待恢复，无法核实账户总预留，暂停新增风险。")
        return
    is_long = dec.get("order_direction") in ("做多", "long")
    new_margin = long_margin if is_long else short_margin
    side = "long" if is_long else "short"
    # 杠杆倍数（用户 2026-11-28 20:45：按趋势强弱和波动率调杠杆，上限 50x）：
    # 趋势因子 × 波动因子。trend_state/atr_pct 周期内有缓存，不重复拉数据。
    # 算不出时倍数为 1.0（不调），不拦单。桥接实盘与对冲名义封顶都用同一倍数。
    lev_mult = 1.0
    try:
        _entry = float(dec.get("entry_price")); _sl = float(dec.get("stop_loss_price"))
        _stop_dist = abs(_entry - _sl) / _entry if _entry else None
        _trend, _tdist = trend_state(inst)
        lev_mult = lev_multiplier(is_long, _tdist, atr_pct(inst), _stop_dist)
        log(f"[{inst}] {tier}：杠杆倍数 {lev_mult:.2f}（趋势偏离 "
            f"{(_tdist * 100 if _tdist is not None else 0):.2f}%）。")
    except Exception as e:
        log(f"[{inst}] {tier}：杠杆倍数计算失败 {e}，用 1.0。")
    rm = None
    if risk_factor is not None:   # r3.7 按风险定仓位（规则单、区间单）
        rm = risk_margin(dec, is_long, risk_factor, lev_mult, sym.get("max_lever"))
        if not rm or rm[0] <= 0:
            log(f"[{inst}] {tier}：按风险算不出仓位（止损距离或杠杆取不到），跳过。")
            return
        long_margin = short_margin = new_margin = rm[0]   # 按计划价估的；实际由桥接按它自己的价格和杠杆算
        log(f"[{inst}] {tier}：按风险定仓——打到止损最多亏 {rm[2]:.2f} USDT（含成本）；按计划价：止损 {rm[3]:.2%}、"
            f"杠杆约 {rm[1]} 倍、保证金约 {rm[0]:.2f}" + ("（单笔上限）" if rm[0] >= MAX_TRADE_MARGIN else ""))
    pos = positions(inst)
    if pos is None:
        log(f"[{inst}] {tier}：查仓位失败（OKX 查询异常），为防重复加仓，本轮跳过。")
        return
    if any(p["posSide"] == side and p["pos"] > 0 for p in pos) and not allow_same_dir_residual and not range_entry:
        # r3.23：区间单豁免——内档成交后边缘档(另一档)是计划中的 scale-in，不算“加仓”；档位去重由 _place_range_sides 按 tier 管
        log(f"[{inst}] {tier}：已有 {side} 仓位，不加仓，跳过。")
        return
    # 同向已有挂单时不重复下单（2026-11-28 11:59 发现：SOXL Tier 2b 和 Tier 2a 各下一张
    # 相同的 4.13 @ 36.25 限价单，成交会翻倍；护栏只查了持仓，没查挂单）。
    # 2026-11-28 12:02 轮：同一检查在 Tier 2a 拦住、Tier 2b 却放行——open_orders 偶发
    # 查询失败时静默返回空列表，护栏被绕过。查挂单失败时宁可跳过本轮，也不下单。
    orders = trade_guard.open_orders(inst)
    if orders is None:
        log(f"[{inst}] {tier}：查挂单失败（OKX 查询异常），为防重复下单，本轮跳过。")
        return
    # r3.23：区间单（range_entry）豁免同向挂单去重——每边本就要挂内档 + 边缘档两张同向限价单（同一轮先后挂，
    # 挂内档后交易所已有它、挂边缘档时这里会误拦，两档退化成单档）。区间单的档位去重由 _place_range_sides 按 tier 管
    # （同一档不重挂、区间移动才撤了重挂）；非区间单仍按原逻辑防 Tier 2a/2b 重复下同一张。
    from pa_agent_bridge_live_soxl import is_close_order
    for o in orders:
        if is_close_order(o):
            continue  # 止盈限价挂单（平仓方向，r2.4）不是入场挂单，不挡新单
        if (o.get("posSide") or "") == side and (o.get("ordType") or "") in ("limit", "post_only") and not range_entry:
            log(f"[{inst}] {tier}：已有同向挂单 {o.get('ordId')} @ {o.get('px')}，不重复下单，跳过。")
            return
    # r3.0：区间单在拿着反向仓时挂是计划中的反手（到边缘时旧仓止盈、新仓开出），不按对冲处理
    # r3.2 审查修正：区间单也按对冲拦（每个标的同一时间只做一个方向；r3.0 的“反手”豁免取消）
    # r3.14（用户 2026-11-30“两边同时挂单”）：恢复 r3.0 反手豁免——区间单（range_entry）照常挂限价单，不按对冲处理
    # （不改市价、不按对面仓位封顶、不 recompute）。否则持着一边的区间仓时，反手那一边会被 ALLOW_HEDGE=False 拦掉。
    is_hedge = any(p["posSide"] != side and p["pos"] > 0 for p in pos)
    if range_entry:
        is_hedge = False
    if is_hedge and rule_market and dec.get("market_client_id"):
        log(f"[{inst}] {tier}：已有反向仓，放弃本次普通轮询入场。")
        return  # this entry intent cannot authorize a separate hedge order
    if is_hedge and trigger_entry and dec.get("trigger_client_id"):
        return  # never route a journaled conditional order through an untracked market submission
    if is_hedge and not ALLOW_HEDGE:
        # 2026-11-29 审查：对冲等于更贵、更复杂的平仓（锁住盈亏、付两份手续费、两条腿各有止损，
        # 震荡里可能两边都被打掉），而 PA 每轮都不记得上一轮的仓位，反向信号很常见。
        log(f"[{inst}] {tier}：已有反向仓位，对冲已关闭（ALLOW_HEDGE=False），不开对冲仓，跳过。")
        return
    if is_hedge:
        log(f"[{inst}] {tier}：已有反向仓位，本次 {side} 单为对冲仓，市价执行。")
        # 对冲用足额保证金（2026-11-28 14:20 优化）：半仓对冲只盖住对面仓位名义的
        # 四分之一，止不住血（XRP 多 1.57 张只对了 0.39 张空）；对冲按足额
        # （多 40 / 空 20）下，额度检查按足额算。
        # 但对冲不超对面仓位（2026-11-28 复查）：足额对冲曾 8 倍于被对冲仓
        # （XRP 空 0.39 张保证金 7.38，对冲多下了 40 保证金 3.16 张，
        # 6 分钟止损 -1.25）。对冲是中和已有风险，不是新开一笔更大的反向仓。
        opp_margin = sum((p.get("margin") or 0) for p in pos if p["posSide"] != side)
        new_margin = new_margin * 2
        if is_long:
            long_margin = long_margin * 2
        else:
            short_margin = short_margin * 2
        if opp_margin > 0:
            new_margin = min(new_margin, opp_margin)
            if is_long:
                long_margin = min(long_margin, opp_margin)
            else:
                short_margin = min(short_margin, opp_margin)
            log(f"[{inst}] {tier}：对冲保证金封顶在对面仓位保证金 {opp_margin}。")
        # 再按名义封顶（2026-11-28 复查 M6）：保证金封顶后，对冲名义仍可达对面约 2 倍
        # （对冲杠杆高于被对冲方向时，如多 10x 对空 5x）。对冲名义 ≤ 对面名义；
        # 杠杆按计划价估算（市价对冲实际按成交价重算，略有出入），算不出时只用保证金封顶。
        try:
            from pa_agent_bridge_live_soxl import dynamic_leverage as _dyn_lev
            opp_contracts = sum((p.get("pos") or 0) for p in pos if p["posSide"] != side)
            px = trade_guard.live_price(inst)
            _sl = dec.get("stop_loss_price")
            if opp_contracts > 0 and px and _sl:
                opp_notional = opp_contracts * px * sym["ct_val"]
                _lev = _dyn_lev(is_long, px, float(_sl), dec.get("trade_confidence"),
                                mult=lev_mult, max_lever=sym.get("max_lever"))
                if _lev and float(_lev) > 0:
                    cap_n = opp_notional / float(_lev)
                    new_margin = min(new_margin, cap_n)
                    if is_long:
                        long_margin = min(long_margin, cap_n)
                    else:
                        short_margin = min(short_margin, cap_n)
                    log(f"[{inst}] {tier}：对冲保证金按名义再封顶到 {cap_n:.2f}。")
        except Exception as e:
            log(f"[{inst}] {tier}：名义封顶计算失败 {e}，只用保证金封顶。")
    used_sym = sum(p["margin"] for p in pos)   # r3.7：每标的上限不再限制（只看总额度、单笔上限）
    all_pos = all_positions()
    if all_pos is None:
        log(f"[{inst}] {tier}：查全部仓位失败（OKX 查询异常），为防超额，本轮跳过。")
        return
    used_total = _system_used_margin(all_pos)   # r3.3：手动仓不算
    # r2.9：还没触发的条件触发单将来会占用保证金，一起算进总额度，几张同时成交也不会超额
    max_margin = None
    risk_send = rm[2] if rm else None
    if rm:   # r3.10：当天已亏 + 所有在做的单打止损会亏的 + 这单，不超过 MAX_DAY_RISK_USDT（超了这单缩小）
        lost = _today_loss()
        if lost is None:
            log(f"[{inst}] {tier}：查不到今天系统单的盈亏，算不了每天上限，这单不做。")
            return
        client_id = dec.get("range_client_id") or dec.get("trigger_client_id") or dec.get("market_client_id")
        open_r = _open_risk_usdt(all_pos, client_id) if client_id else _open_risk_usdt(all_pos)
        day_room = day_risk_limit() - lost - open_r
        if day_room < min(rm[2], 1.0):
            log(f"[{inst}] {tier}：今天已亏 {lost:.2f} + 在做的单打止损会亏 {open_r:.2f}，已到每天上限 "
                f"{day_risk_limit():g}，跳过。")
            return
        if day_room < rm[2]:
            log(f"[{inst}] {tier}：今天已亏 {lost:.2f} + 在做的单打止损会亏 {open_r:.2f}，离每天上限 {day_risk_limit():g} "
                f"只剩 {day_room:.2f}：这单打到止损最多亏 {rm[2]:.2f} → {day_room:.2f}。")
            risk_send = round(day_room, 4)
            new_margin = long_margin = short_margin = round(new_margin * day_room / rm[2], 4)
    if rm:   # r3.7：按风险定仓的单，桥接算出的保证金不超过单笔上限、总额度剩余、可用余额（剩得少就缩小，不整单放弃）
        avail = usdt_avail()
        max_margin = round(min(MAX_TRADE_MARGIN, total_margin() - used_total - reserved_margin, avail * 0.95), 4)
        if max_margin < min(new_margin, RISK_MIN_MARGIN):
            log(f"[{inst}] {tier}：额度不够（总额度 {total_margin():g}，已有 {used_total}"
                + (f" + 未触发的单 {reserved_margin}" if reserved_margin else "")
                + f"；可用 USDT {avail}），这单约要 {new_margin:.2f}，跳过。")
            return
        if max_margin < new_margin:
            log(f"[{inst}] {tier}：额度只剩 {max_margin:.2f}，这单按它缩小（打到止损少亏）。")
            new_margin = max_margin
    elif used_total + reserved_margin + new_margin > total_margin():
        log(f"[{inst}] {tier}：将超总额度 {total_margin():g} 上限（全部已有 {used_total}"
            + (f" + 未触发的触发单 {reserved_margin}" if reserved_margin else "")
            + f" + 新增 {new_margin}），跳过。")
        return
    if not rm:
        avail = usdt_avail()
        if avail < new_margin:
            log(f"[{inst}] {tier}：交易账户可用 USDT {avail} 不足 {new_margin}，跳过。")
            return
    log(f"[{inst}] {tier}：护栏通过：本标的已用 {used_sym}，全部已用 {used_total}，"
        f"可用 {avail}，本次新增 {new_margin}。执行桥接。")
    min_conf = TIER2_MIN_CONFIDENCE if tier != "Tier 1" else MIN_CONFIDENCE
    cmd = [sys.executable, "pa_agent_bridge_live_soxl.py", "--decision", str(dec_path),
           "--inst-id", inst, "--symbol", sym["symbol"],
           "--ct-val", str(sym["ct_val"]), "--lot-sz", str(sym["lot_sz"]),
           "--tick-sz", str(sym["tick_sz"]),
           "--min-confidence", str(min_conf),
           "--long-margin", str(long_margin),
           "--short-margin", str(short_margin),
           "--lev-mult", str(lev_mult),
           "--execute", "--confirm-live"]
    eff_max_lever = sym.get("max_lever")
    if brooks_rules.macro_trend_3r_profile_enabled():
        eff_max_lever = min(int(eff_max_lever or 20), 20)
    if eff_max_lever:   # r3.8：交易所这个合约的最大杠杆（或 macro_trend_3r 的 20x 封顶）
        cmd += ["--max-lever", str(int(eff_max_lever))]
    if rm:   # r3.7 审查修正：张数由桥接按它自己的价格和杠杆算
        cmd += ["--risk-usdt", str(round(risk_send, 6)), "--max-margin", str(max_margin),
                "--min-risk-pct", str(MIN_RISK_PCT)]
    if range_entry:
        cmd.append("--range-entry")           # r3.0：区间单（只做挂单 + 附带止损），不等成交
        if dec.get("range_client_id"):
            cmd += ["--range-client-id", dec["range_client_id"], "--range-intent-db", str(_range_intent_db())]
    elif trigger_entry and not is_hedge:
        if dec.get("trigger_client_id"):
            cmd += ["--trigger-client-id", dec["trigger_client_id"], "--trigger-intent-db", str(_trigger_intent_db())]
        cmd.append("--trigger-entry")         # r2.9：挂条件触发单，不在这里市价进场
    elif force_market or is_hedge:
        cmd.append("--force-market")
        if rule_market and not is_hedge:
            cmd += ["--rule-market-max-chase-r", str(RULES_MAX_CHASE_R)]
    if is_hedge:
        cmd.append("--recompute-protection")
    r = run(cmd, timeout=300)
    log(f"[{inst}] {tier} 桥接执行输出：\n" + r.stdout[-2000:]
        + (("\nSTDERR: " + r.stderr[-1000:]) if r.stderr else ""))
    if rule_market and not is_hedge and "RULE_MARKET_SUBMITTED=1" not in (r.stdout or "").splitlines():
        log(f"[{inst}] {tier}：桥接未确认轮询市价主单提交，本次不认领仓位。")
        return False
    risk_real = None
    if rm:   # r3.7：桥接实际用的保证金、打到止损约亏多少；取不到按上限记（占额度宁多不少）
        mm = re.search(r'"margin_usdt": ([0-9.eE+-]+)', r.stdout or "")
        mr = re.search(r'"risk_usdt": ([0-9.eE+-]+)', r.stdout or "")
        new_margin = float(mm.group(1)) if mm else max_margin
        risk_real = float(mr.group(1)) if mr else None
    # 执行意图记录（2026-11-29 审查）：每次真正调用桥接下单记一行，带配置版本和 Tier；
    # 事后与 OKX 成交记录按时间/标的/方向对上，就能按版本、按 Tier 统计盈亏。
    _append_jsonl(TRADE_JOURNAL, {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epoch": round(time.time(), 1),  # r2.3：进程时区不固定，按 epoch 和 OKX 平仓记录对时间
        "config_version": CONFIG_VERSION,
        "tier": tier,
        "setup": dec.get("setup"),               # A3 前置（2026-12-01）：按 setup 归因胜率（趋势 H1/H2/L2…；区间 = 区间）
        "range_tier": dec.get("range_tier"),     # r3.23 两档：inner / edge（趋势单为 None）
        "inst": inst,
        "side": side,
        "order_type": dec.get("order_type"),
        "entry": dec.get("entry_price"),
        "stop": dec.get("stop_loss_price"),
        "tp1": dec.get("take_profit_price"),
        "tp2": dec.get("take_profit_price_2"),
        "tp3": dec.get("take_profit_price_3"),        # r3.2 分段止盈 / 止损
        "stages": dec.get("stop_stages") or [],
        "confidence": dec.get("trade_confidence"),
        "margin": new_margin,
        "risk_usdt": risk_real,                          # r3.7：桥接按实际张数算的打到止损约亏多少（含成本）
        "risk_target": round(risk_send, 4) if rm else None,   # r3.7：这一档能亏的钱（r3.10：按每天上限缩过的）
        "max_margin": max_margin,
        "lev_mult": round(lev_mult, 3),
        "bridge_rc": r.returncode,
        "bridge_tail": (r.stdout or "")[-300:],
        "entry_mode": "range" if range_entry else "trigger" if (trigger_entry and not is_hedge) else (
            "market" if (force_market or is_hedge) else "limit"),
    })
    try:
        r.new_margin = new_margin   # r3.7：这一单实际用的保证金（未触发的触发单 / 区间挂单占额度要用）
        r.risk_usdt = risk_real or risk_send   # r3.10：这一单打到止损会亏多少（挂单记下来，算在做的单的风险）
    except Exception:
        pass
    return r


def _record_tier2b_shadow(sym, plan, why, live_px):
    """Tier 2b 影子模式（2026-11-29 审查）：只记录本来会下的单，不写计划文件、不调桥接、不下单。
    事后用 K 线回放这些记录（是否触及入场、之后先到 TP1 还是先到止损），
    统计出期望为正再把 TIER2B_MODE 改成 "live"。"""
    dec = plan["stage2_decision"]
    is_long = dec.get("order_direction") in ("做多", "long")
    trend, dist = trend_state(sym["inst"])
    ok_t, why_t = trend_allows(trend, dist, is_long)
    log(f"[{sym['inst']}] Tier 2b 影子模式（只记录不下单）：{why}；"
        f"趋势过滤{'通过' if ok_t else '否决'}（{why_t}）。")
    _append_jsonl(TIER2B_SHADOW_LOG, {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epoch": round(time.time(), 1),
        "config_version": CONFIG_VERSION,
        "inst": sym["inst"],
        "live_px": live_px,
        "trend_ok": ok_t,
        "trend_reason": why_t,
        "plan": dec,
    })


def timeframe_for(sym):
    """标的的 PA 周期：股票组用 TIMEFRAME_STOCKS，其余（币）用 TIMEFRAME_CRYPTO。"""
    stock_names = {s["symbol"] for s in POOL_STOCKS}
    return TIMEFRAME_STOCKS if sym["symbol"] in stock_names else TIMEFRAME_CRYPTO


def pa_command(sym, timeframe):
    out_dir = f"headless_out_{sym['symbol'].lower()}_live"
    return [str(VENV_PY), "run_pa_with_vault.py", sym["symbol"], out_dir,
            "okx", "extreme_aggressive", timeframe]


def symbols_for_pa(selected, limit=None):
    """本轮要跑 PA 的标的：去掉连续亏损暂停的、15m 波动太小的（2026-11-29 r2.2 省 token 预筛）。
    limit（r2.4 币轮换用）：按顺序收够 limit 个就停，后面的不再查、不记日志。"""
    todo = []
    for s in selected:
        if limit is not None and len(todo) >= limit:
            break
        try:
            # 连续亏损暂停（2026-11-28 13:40 优化）：2 小时内 2 次亏损平仓就暂停该标的开新仓，
            # 等记录滑出窗口再恢复；防护照常跑。查询失败按暂停处理（绝不可当成 0 次）。
            n_lose = trade_guard.recent_losing_closes(s["inst"])
            if n_lose is None:
                log(f"[{s['inst']}] 亏损次数查询失败，保守暂停开新仓（防护照常）。")
                continue
            if n_lose >= 2:
                log(f"[{s['inst']}] 2 小时内已亏损平仓 {n_lose} 次，暂停开新仓（防护照常）。")
                continue
            a = atr_pct(s["inst"])
            if a is not None and a < PA_SKIP_ATR_PCT:
                log(f"[{s['inst']}] 15m 波动 {a:.3%} 低于 {PA_SKIP_ATR_PCT:.2%}，结构止损难以达到最小止损距离，"
                    "跳过本轮 PA（不调用模型，省 token）。")
                continue
            # 2026-11-29 r2.3：记下进入 PA 的标的的波动，自动审查据此调 PA_SKIP_ATR_PCT
            log(f"[{s['inst']}] 15m 波动 {a:.3%}，进入本轮 PA。" if a is not None
                else f"[{s['inst']}] 15m 波动取不到，照常进入本轮 PA。")
            todo.append(s)
        except Exception as e:
            log(f"[{s['inst']}] 本轮预筛异常：{e}")
    return todo


def rotate_crypto(n=None):
    """本轮要分析的币（2026-11-29 r2.4）：币池按 15m 波动从大到小排，依次过预筛，取前 n 个。
    波动取不到的排最后（只在前面不够 n 个时才轮到它们）。"""
    n = n or CRYPTO_SLOTS
    scored = []
    for s in _active(POOL_CRYPTO):   # r3.8：只轮能开新仓的
        try:
            a = atr_pct(s["inst"])
        except Exception:
            a = None
        scored.append((a if a is not None else -1.0, s))
    scored.sort(key=lambda x: -x[0])
    log("[选标] 币按 15m 波动排序：" + ", ".join(
        f"{s['symbol']} {a:.3%}" if a >= 0 else f"{s['symbol']} ?" for a, s in scored)
        + f"（依次过预筛，取前 {n} 个）")
    return symbols_for_pa([s for _, s in scored], limit=n)


def _load_pending():
    import rule_pending_ledger
    return rule_pending_ledger.read(RULES_PENDING_FILE)


def _poll_ready(st):
    import rule_pending_ledger
    return rule_pending_ledger.poll_ready(st)


def _atomic_write(path, text):
    """先写临时文件再改名（r3.2 审查修正：进程在写的时候被杀，下一轮读到半个文件会当成空，交易所上的单就失管了）。"""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _save_pending(pend):
    try:
        from range_order_intent import write_snapshot
        write_snapshot(RULES_PENDING_FILE, json.dumps(pend, ensure_ascii=False, indent=1))
        return True
    except Exception as e:
        log(f"[规则] 写待触发形态失败：{e}")
        return False


def _market_of(sym):
    """按 instId 认市场（r3.8：标的池会按候选池缓存换成新的条目，不按整个条目比）。"""
    inst = sym.get("inst") if isinstance(sym, dict) else None
    return "stocks" if any(x["inst"] == inst for x in POOL_STOCKS) else "crypto"


def us_close_info(now_utc=None):
    """当天美股收盘信息：(是否交易日, 美东现在时间, 当天收盘时刻)。提前收盘日 13:00；时区不可用返回 (False, None, None)。"""
    try:
        from zoneinfo import ZoneInfo
        now_et = (now_utc or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    except Exception:
        return False, None, None
    day = now_et.date().isoformat()
    trading = now_et.weekday() < 5 and day not in US_MARKET_HOLIDAYS
    close_t = dtime(13, 0) if day in US_EARLY_CLOSES else dtime(16, 0)
    return trading, now_et, now_et.replace(hour=close_t.hour, minute=close_t.minute, second=0, microsecond=0)


def stock_entries_closed(now_utc=None):
    """股票不开新仓的时候：非交易日，开盘后头 STOCK_OPEN_BUFFER_MIN 分钟（r3.4：竞价和开盘那一下乱跳），
    或收盘前 STOCK_NO_NEW_BEFORE_CLOSE_MIN 分钟起。"""
    trading, now_et, close_dt = us_close_info(now_utc)
    if not trading:
        return True
    if now_et < now_et.replace(hour=9, minute=30, second=0, microsecond=0) + timedelta(minutes=STOCK_OPEN_BUFFER_MIN):
        return True
    return now_et >= close_dt - timedelta(minutes=STOCK_NO_NEW_BEFORE_CLOSE_MIN)


def _stock_entries_stopped(system, now_utc=None):
    """股票的这套系统现在该不该停止开新仓（r3.2）：交易时段的系统按收盘前 1 小时（stock_entries_closed）；
    休市时段的系统（stocks1h / stocks15）按离正股开始交易不到 1 小时、或者正股已经在交易（同区间系统）。"""
    if MARKET_RULES.get(system or "", {}).get("closed"):
        return not range_entries_allowed(now_utc)
    return stock_entries_closed(now_utc)


def _trigger_algo_detail(algo_id=None, *, client_id=None):
    """只读按 ID 查父单。CLI 1.5.2 的 algo orders --history 只展示 effective，不展示已撤父单。"""
    import base64
    import hashlib
    import hmac
    import http.client
    from urllib.parse import urlencode

    # 本项目所有 OKX 命令都显式传 --profile live；同名 profile 仍可配置 demo、区域或代理。
    # OAuth、代理和自定义主机交由 CLI；此适配器绝不猜账户或把签名发往其他地址。
    config = Path.home() / ".okx" / "config.toml"
    profile = {}
    if config.exists():
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        with config.open("rb") as handle:
            profile = tomllib.load(handle).get("profiles", {}).get("live", {})
    def credential(env, name):
        return os.environ[env].strip() if env in os.environ else profile.get(name)
    key = credential("OKX_API_KEY", "api_key")
    secret = credential("OKX_SECRET_KEY", "secret_key")
    phrase = credential("OKX_PASSPHRASE", "passphrase")
    sites = {"global": "www.okx.com", "eea": "eea.okx.com", "us": "us.okx.com", "tr": "tr.okx.com"}
    site = (os.environ.get("OKX_SITE") or "").strip() or (profile.get("site") or "global").strip()
    if not (key and secret and phrase and site in sites) or profile.get("proxy_url"):
        return None
    base = os.environ.get("OKX_API_BASE_URL", profile.get("base_url", "https://" + sites[site])).strip().rstrip("/")
    if base not in {"https://" + host for host in sites.values()}:
        return None
    query = {"algoClOrdId": str(client_id)} if client_id else {"algoId": str(algo_id)}
    path = "/api/v5/trade/order-algo?" + urlencode(query)
    stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    signature = base64.b64encode(hmac.new(secret.encode(), (stamp + "GET" + path).encode(),
                                          hashlib.sha256).digest()).decode()
    headers = {"OK-ACCESS-KEY": key, "OK-ACCESS-PASSPHRASE": phrase,
               "OK-ACCESS-TIMESTAMP": stamp, "OK-ACCESS-SIGN": signature}
    if os.environ.get("OKX_DEMO") in ("true", "1") or profile.get("demo") is True:
        headers["x-simulated-trading"] = "1"
    conn = http.client.HTTPSConnection(base.removeprefix("https://"), timeout=8)
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        return json.loads(response.read()) if response.status == 200 else None
    finally:
        conn.close()


def _trigger_algo_row(inst, algo_id):
    """匹配精确的 algoId / instId。无法直接查看时仍可用既有 CLI 的 effective 历史。"""
    try:
        rows = _manual_rows(_trigger_algo_detail(algo_id))
    except Exception:
        rows = None  # 凭证、网络、响应的原文不写日志
    if not rows:
        try:
            rows = _manual_rows(okx_json("swap", "algo", "orders", "--instId", inst,
                                                "--ordType", "trigger", "--history"))
        except Exception:
            rows = None
    return next((r for r in rows or [] if isinstance(r, dict) and str(r.get("algoId")) == str(algo_id)
                 and r.get("instId") == inst and r.get("ordType") == "trigger"), None)


def _trigger_intent_db():
    return RULES_PENDING_FILE.with_suffix(".trigger-intents.sqlite3")


def _has_trigger(st):
    return bool(st.get("algo_id") or st.get("trigger_client_id"))


def _recover_trigger_submission(inst, st):
    """Resolve a send fence; absence from public/account lists is never proof of rejection."""
    if st.get("algo_id"):
        return "accepted"
    client = st["trigger_client_id"]
    import range_order_intent as intent
    try:
        phase, algo = intent.recover(_trigger_intent_db(), client)
    except Exception:
        phase, algo = "unknown", None
    if phase == "aborted":
        if st.get("cancel_reason"):
            return "discarded"  # a withdrawn request must not be revived as a polling entry
        # Atomic fencing prevents a delayed child from starting after this decision.
        st.pop("trigger_client_id", None)
        st.update(mode="poll", margin=0.0, risk=0.0)
        return "not_sent"
    if phase == "rejected":
        return "rejected"
    if phase != "accepted" or not algo:
        def exact(rows):
            for row in rows or ():
                if (isinstance(row, dict) and row.get("algoClOrdId") == client
                        and row.get("instId") == inst and row.get("ordType") == "trigger"
                        and row.get("posSide") == st["side"]):
                    oid = str(row.get("algoId") or "")
                    if oid.isascii() and oid.isdecimal() and int(oid) > 0:
                        return oid
            return None

        try:
            algo = exact(_manual_rows(_trigger_algo_detail(client_id=client)))
        except Exception:
            algo = None
        if not algo:
            for flags in ((), ("--history",)):
                try:
                    algo = exact(_manual_rows(okx_json("swap", "algo", "orders", "--instId", inst,
                                                       "--ordType", "trigger", *flags)))
                except Exception:
                    continue
                if algo:
                    break
    if not algo:
        log(f"[{inst}] [规则] 条件单提交结果未知，按 algoClOrdId={client} 核查；保留预留额度，不重发不转轮询")
        return "unknown"
    st.update(algo_id=str(algo), mode="trigger")
    return "accepted"


def _cancel_trigger(inst, st, why):
    """撤单的受理回执不代表终态；无论回执如何，按父单、子单和持仓对账后才释放。"""
    if st and st.get("trigger_client_id") and not st.get("algo_id"):
        result = _recover_trigger_submission(inst, st)
        if result == "unknown":
            return False
    algo = (st or {}).get("algo_id")
    if not algo:
        return True
    try:
        r = run(["okx", "--profile", _okx_profile(), "--json", "swap", "algo", "cancel", "--instId", inst,
                 "--algoId", str(algo)], timeout=60)
        rows = _manual_rows(json.loads(r.stdout)) if r.returncode == 0 else None
        ack = any(isinstance(row, dict) and str(row.get("algoId")) == str(algo)
                  and str(row.get("sCode")) == "0" for row in rows or [])
    except Exception:
        ack = False
    log(f"[{inst}] [规则] 撤触发单 {algo}（{why}）：{'受理' if ack else '回执未确认'}，核对交易所终态")
    return _reconcile_trigger(inst, st)


def _drop_pending(pend, inst, why):
    """移除一个待触发单，有交易所触发单的先撤；撤不掉就留着并记下原因，下一轮再撤（绝不让触发单失管）。"""
    st = pend.get(inst)
    if not st:
        return True
    if st.get("market_client_id"):
        if not _reconcile_rule_market(inst, st):
            return False
        pend.pop(inst, None)
        return True
    if not _cancel_trigger(inst, st, why):
        st["cancel_reason"] = why
        return False
    pend.pop(inst, None)
    return True


def _pending_trigger_ids(inst):
    """交易所上该标的还在等触发的条件触发单 algoId；查询失败返回 None。默认的算法单查询看不到触发单，
    必须带 --ordType trigger（2026-11-30 实测）。"""
    d = okx_json("swap", "algo", "orders", "--instId", inst, "--ordType", "trigger")
    if d is None or d == {}:
        return None
    if isinstance(d, dict) and d.get("code") not in (None, "0"):
        return None
    rows = d if isinstance(d, list) else (d.get("data") or [] if isinstance(d, dict) else [])
    return {str(r.get("algoId")) for r in rows if isinstance(r, dict) and r.get("algoId")
            and r.get("state") == "live"}


def flat_stocks_before_close(now_utc=None):
    """股票不过夜（r2.7，用户选“收盘前平仓”）：收盘前 15 分钟到收盘后 30 分钟，市价平掉当天（美东）
    开盘后开的股票仓，并撤掉股票的待触发单（r2.9 起连交易所触发单一起撤）。以前留下的仓位照常由防护管。"""
    trading, now_et, close_dt = us_close_info(now_utc)
    if not trading:
        return
    if not (close_dt - timedelta(minutes=STOCK_FLAT_BEFORE_CLOSE_MIN) <= now_et
            < close_dt + timedelta(minutes=STOCK_FLAT_RETRY_AFTER_CLOSE_MIN)):
        return
    open_ms = now_et.replace(hour=9, minute=30, second=0, microsecond=0).timestamp() * 1000
    stock_insts = {x["inst"] for x in POOL_STOCKS}
    pend = _load_pending()
    dropped = [k for k in list(pend) if k in stock_insts]
    if dropped:
        for k in dropped:
            _drop_pending(pend, k, "股票收盘前")
        _save_pending(pend)
        log(f"[规则] 收盘前撤销股票的待触发突破单：{dropped}")
    for x in POOL_STOCKS:
        pos = positions(x["inst"])
        if pos is None:
            log(f"[{x['inst']}] 收盘前平仓：查仓位失败，下一轮重试。")
            continue
        for q in pos:
            if q["pos"] > 0 and (q.get("cTime") or 0) >= open_ms:
                if _owner(x["inst"], q) != "system":
                    log(f"[{x['inst']}] 收盘前平仓：{q['posSide']} 仓不是系统开的（手动单），不平。")
                    continue
                log(f"[{x['inst']}] 收盘前平仓：{q['posSide']} 仓 {q['pos']} 张（今天开的，不过夜），市价平掉。")
                trade_guard.close_position_market(x["inst"], q["posSide"], log)


def _manual_rows(d):
    if d is None or d == {}:
        return None
    if isinstance(d, dict) and d.get("code") not in (None, "0"):
        return None
    rows = d.get("data") if isinstance(d, dict) else d
    return rows if isinstance(rows, list) else None


def manual_busy_insts(now=None):
    """用户正在手动操作的标的：有手动仓（防护判为不是系统开的，含混了手动单的仓），或有手动挂单（普通挂单、
    止盈止损条件单、计划委托里不带 tag=CLI 的）；最后一次看到之后 MANUAL_COOLDOWN_MIN 分钟内也算。
    全账户查一遍（持仓、挂单、条件单、计划委托各一次）。某项查询失败就只按上次记下的时间算，不当成没有。"""
    now = time.time() if now is None else now
    pool = {s["inst"] for s in POOL}
    try:
        seen = json.loads(MANUAL_BUSY_FILE.read_text(encoding="utf-8"))
        seen = seen if isinstance(seen, dict) else {}
    except Exception:
        seen = {}
    active = set()
    system_sides = set()   # 系统仓所在的方向：上面的止损止盈算系统的（附带止损不一定带 tag）
    detect_ok = True       # P1-4（r3.24 审计）：本轮账户枚举是否成功——失败就不据此解除手动占用（否则持仓查询连续失败会悄悄解锁、系统与用户手动仓在同标的对打）
    try:
        pos_rows = _manual_rows(okx_json("account", "positions"))
        if pos_rows is None:
            detect_ok = False   # 持仓查询失败（关键）：这一轮判不准手动仓，不解除占用
        for e in pos_rows or []:
            inst = e.get("instId")
            if inst in pool and float(e.get("pos") or 0) > 0:
                q = {"posSide": e.get("posSide"), "pos": float(e.get("pos") or 0),
                     "cTime": float(e.get("cTime") or 0) or None, "avgPx": float(e.get("avgPx") or 0) or None}
                owner = _owner(inst, q)
                if owner == "manual":
                    active.add(inst)
                elif owner == "system":
                    system_sides.add((inst, e.get("posSide")))
                    SYSTEM_POS_INSTS.add(inst)
        for o in _manual_rows(okx_json("swap", "orders", "--state", "live")) or []:
            if o.get("instId") in pool and not trade_guard.is_system_order(o):
                active.add(o["instId"])
        for args in (("swap", "algo", "orders"), ("swap", "algo", "orders", "--ordType", "trigger")):
            for a in _manual_rows(okx_json(*args)) or []:
                inst = a.get("instId")
                ours_side = (inst, a.get("posSide")) in system_sides   # 系统仓那个方向上的止损止盈算系统的
                if inst in pool and not ours_side and not trade_guard._ours_algo(a, inst, a.get("posSide")):
                    active.add(inst)
    except Exception as e:
        detect_ok = False
        log(f"[手动] 判断用户手动操作出错：{e}（本轮按上次记下的时间算，且不解除手动占用）")
    for inst in sorted(active):
        if inst not in seen:
            log(f"[{inst}] [手动] 用户在手动操作这个标的，系统暂停这个标的（不开新单、撤掉系统挂着的入场单）")
        seen[inst] = round(now, 1)
    if detect_ok:   # P1-4：只有本轮成功枚举过账户才允许冷却到期解锁；查询失败时保留全部手动占用（宁可多暂停、不误解锁）
        for inst in [k for k, t in seen.items() if now - float(t or 0) >= MANUAL_COOLDOWN_MIN * 60]:
            log(f"[{inst}] [手动] 用户 {MANUAL_COOLDOWN_MIN} 分钟没在这个标的手动操作了，系统恢复交易")
            seen.pop(inst, None)
    try:
        MANUAL_BUSY_FILE.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        log(f"[手动] 写手动操作记录失败：{e}")
    return set(seen)


def _correlated_busy(symbol, busy_insts):
    """busy_insts 里同组（CORRELATION_GROUPS）在做的标的数达到该组上限，就返回其中一个的 symbol（表示这组满了、不再加），
    没满返回 None。r3.2 起默认同组同一时间只做一个；r3.16（用户 2026-12-01“标准收紧”）：crypto_majors（BTC/ETH/SOL）上限 2。"""
    grp = CORRELATION_GROUPS.get(symbol)
    if not grp:
        return None
    mates = [x["symbol"] for x in POOL
             if x["inst"] in busy_insts and x["symbol"] != symbol and CORRELATION_GROUPS.get(x["symbol"]) == grp]
    return mates[0] if len(mates) >= GROUP_MAX_CONCURRENT.get(grp, 1) else None


def _system_active_insts(market):
    """这个市场里系统正在做的标的：顺势系统的待触发单、区间系统的挂单 / 仓位、系统的仓位（r3.2 合计上限用）。"""
    pool = {x["inst"] for x in (POOL_STOCKS if market == "stocks" else POOL_CRYPTO)}
    insts = {k for k in _load_pending() if k in pool}
    insts |= {k for k, v in _load_range().items() if k in pool and (v.get("orders") or v.get("filled"))}
    insts |= {k for k in SYSTEM_POS_INSTS if k in pool}
    return insts


def _market_full(inst):
    """这个标的的市场已经有 MAX_SYMBOLS_PER_MARKET 个别的标的在做（它自己不算）。"""
    market = "stocks" if any(x["inst"] == inst for x in POOL_STOCKS) else "crypto"
    return len(_system_active_insts(market) - {inst}) >= MAX_SYMBOLS_PER_MARKET


def _owner(inst, q):
    """这笔仓是不是系统开的（r3.0：防护只管系统单）；判断出错返回 \"unknown\"（按不是系统的处理，不碰）。"""
    try:
        return trade_guard.position_owner(inst, q)
    except Exception as e:
        log(f"[{inst}] 判断仓位归属出错：{e}（按手动单处理，不碰）")
        return "unknown"


def _mark_mixed(inst, side, c_time):
    """记下这笔仓混了手动单（防护按手动单处理）；失败只记日志。"""
    try:
        trade_guard.mark_mixed(inst, side, c_time)
        return True
    except Exception as e:
        log(f"[{inst}] 记混合仓失败：{e}")
        return False


def _mark_owned(inst, side, c_time, source, sz=None, entry_order_ids=None):
    """记下这笔仓是系统开的（触发单 / 区间单成交时）；失败只记日志，不影响本轮。
    sz（r3.2 审查修正）：顺势单成交时的张数，之后仓位变大就按手动仓处理。"""
    try:
        if entry_order_ids:
            trade_guard.mark_owned(inst, side, c_time, source, sz, sorted(entry_order_ids))
        elif sz:
            trade_guard.mark_owned(inst, side, c_time, source, sz)
        else:
            trade_guard.mark_owned(inst, side, c_time, source)
        return True
    except Exception as e:
        log(f"[{inst}] 记系统仓失败：{e}")
        return False


def _rule_order_context(sym, st, order_type):
    """规则单下单前的共同步骤：1H 趋势过滤（同 Tier 1）→ 写桥接认得的决策文件。
    返回 (dec, dec_path, tier_label, factor)；被否决或写文件失败返回 None。"""
    inst = sym["inst"]
    if brooks_rules.range_net_rr_profile_enabled():
        return None
    is_long = st["side"] == "long"
    market = st.get("market") or _market_of(sym)
    tier = st.get("tier") or "确认"
    system = st.get("system") or market
    tier_label = f"{MARKET_RULES.get(system, MARKET_RULES[market])['label']}-{tier}"   # r3.2：休市时段的股票是“股休-”
    trend, dist = trend_state(inst)
    ok_t, why_t = trend_allows(trend, dist, is_long)
    if not ok_t:
        log(f"[{inst}] {tier_label}：1H 趋势否决：{why_t}，不开仓。")
        return None
    dec = {"order_type": order_type, "order_direction": "做多" if is_long else "做空",
           "setup": st.get("setup"),   # A3 前置：把 setup（H1/H2/L2…）带进 dec → 写进 trade_journal
           "entry_price": st["entry"], "stop_loss_price": st["stop"],
           "take_profit_price": st["tp1"], "take_profit_price_2": st["tp2"],
           "take_profit_price_3": st.get("tp3"), "stop_stages": st.get("stages") or [],   # r3.2 分段
           "runner": st.get("runner"), "runner_atr": st.get("runner_atr"),   # r3.26.1（#4）：强趋势末段留尾仓
           "trade_confidence": st.get("confidence") or 60, "estimated_win_rate": st.get("win"),
           "cost_loss_pct": st.get("cost_loss_pct")}   # r3.7：按风险定仓把亏损侧成本算进去
    if order_type == "市价单":
        dec.update(market_client_id=st.get("market_client_id"), market_send_db=st.get("market_send_db"))
        dec["cost_win_pct"] = st.get("cost_win_pct")
        dec["pullback"] = bool(st.get("pullback") and st.get("breakout_px") is not None)
    dec_path = BASE / f"headless_out_{sym['symbol'].lower()}_rules" / "decision_summary.json"
    try:
        dec_path.parent.mkdir(parents=True, exist_ok=True)
        dec_path.write_text(json.dumps({"symbol": sym["symbol"], "source": "brooks_rules",
                                        "setup": st.get("setup"), "tier": tier_label,
                                        "stage2_terminal": {"outcome": "trade", "node_id": "rules"},
                                        "stage2_decision": dec}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
    except Exception as e:
        log(f"[{inst}] {tier_label}：写决策文件失败 {e}，不开仓。")
        return None
    factor = {"提前": RULES_EARLY_MARGIN_FACTOR, "15m": RULES_FAST_MARGIN_FACTOR,
              "试仓": RULES_TRIAL_MARGIN_FACTOR}.get(tier, RULES_MARGIN_FACTOR)
    if MARKET_RULES.get(system, {}).get("closed"):
        factor = min(factor, STOCK_CLOSED_MARGIN_FACTOR)   # r3.2：休市时段的股票顺势单最多四分之一仓（试仓照样八分之一）
    # r3.2 周线参考（用户“以日线为主要，周线来参考”“历史数据也要考虑的”）：周线 520 反向、顶着 52 周高 / 低点做，
    # 仓位各减半（最低四分之一）；只减不加。用三年的日线 / 周线（股票用正股的），拿不到就不调
    try:
        import market_history
        ctx = market_history.htf_context(sym["symbol"], inst, price=float(st["entry"]))
        hf, why = market_history.htf_factor(ctx, is_long)
        st["htf"] = {"factor": hf, "why": why, "pos52": None if ctx.get("pos52") is None else round(ctx["pos52"], 3),
                     "weekly": None if not ctx.get("weekly") else ("above" if ctx["weekly"]["above"] else "below"),
                     "src": ctx.get("src_weekly")}
        if hf < 1:
            log(f"[{inst}] {tier_label}：周线参考——{why}，仓位 × {hf:g}")
            factor *= hf
    except Exception as e:
        log(f"[{inst}] {tier_label}：周线参考取不到（{e}），仓位不调。")
    return dec, dec_path, tier_label, factor


def _claim_trigger_fill(inst, st, q, fill_sz, opened, last_fill, entry_order_ids=None):
    """按关联开仓子单的成交张数及交易所时间核对持仓。旧记录无需计划张数。"""
    ctime = _num(q.get("cTime"))
    size = _num(q.get("pos"))
    if not ctime or not size or size <= 0:
        return False
    if ctime > last_fill:
        return False  # 成交后另开的仓，不认领它
    prior = st.get("trigger_claim") or {}
    attributable = fill_sz
    if prior.get("ctime") == ctime:
        # 上次已减掉的仓位不能再用同一份累计成交量认回来；新增张数须有新增子单成交。
        attributable = prior["pos"] + max(0.0, fill_sz - prior["acc"])
    if ctime < opened or size > min(fill_sz, attributable) + 1e-9:
        log(f"[{inst}] [规则] 现仓早于子单或大于已核实成交量 {fill_sz:g}：按混合仓保护手工部分")
        return _mark_mixed(inst, st["side"], ctime)
    if not _mark_owned(inst, st["side"], ctime, "trigger", sz=size, entry_order_ids=entry_order_ids):
        return False
    st["trigger_claim"] = {"ctime": ctime, "pos": size, "acc": fill_sz}
    return True


def _trigger_filled_at(inst, side, filled_orders, when):
    """持仓创建时刻必须对应这张子单的实际成交。多次成交时按 ordId 查成交明细。"""
    if when in filled_orders.values():
        return True
    for oid, latest in filled_orders.items():
        if when > latest:
            continue
        rows = _manual_rows(okx_json("swap", "fills", "--instId", inst, "--ordId", oid))
        if any(isinstance(f, dict) and str(f.get("ordId")) == oid and f.get("instId") == inst
               and f.get("posSide") == side and f.get("side") == ("buy" if side == "long" else "sell")
               and (_num(f.get("fillSz")) or 0) > 0 and (_num(f.get("fillTime")) or _num(f.get("ts"))) == when
               for f in rows or []):
            return True
    return False


def _trigger_position_closed(inst, side, opened, last_fill, qty, filled_orders):
    """子单成交后已经平仓，仅在交易所历史能解释本次开仓和所有成交张数时收尾。"""
    rows = _manual_rows(okx_json("account", "positions-history", "--instType", "SWAP",
                                        "--instId", inst, "--limit", "100"))
    return any(isinstance(q, dict) and q.get("instId") == inst and q.get("posSide") == side
               and opened <= (_num(q.get("cTime")) or 0) <= last_fill
               and (_num(q.get("uTime")) or 0) >= last_fill
               and (_num(q.get("closeTotalPos")) or 0) + 1e-9 >= qty
               and _trigger_filled_at(inst, side, filled_orders, _num(q.get("cTime"))) for q in rows or [])


def _trigger_is_resolved(inst, st):
    """先按父单挑出子单，再用每张子单的一次快照同时验证状态、方向和累计成交量。"""
    parent = _trigger_algo_row(inst, st["algo_id"])
    if not parent or parent.get("posSide") != st.get("side"):
        return False
    state = parent.get("state")
    if state not in ("effective", "partially_effective", "canceled", "order_failed"):
        return False
    ids = parent.get("ordIdList") or []
    if not isinstance(ids, list):
        return False
    ids = list(dict.fromkeys(str(oid) for oid in [parent.get("ordId"), *ids] if oid))
    if not ids:
        actual = parent.get("actualSz")
        if (state in ("canceled", "order_failed") and not parent.get("subAlgoIdList")
                and (actual in (None, "") or _num(actual) == 0)):
            log(f"[{inst}] [规则] 触发单 {st['algo_id']} 已不在交易所待触发列表，确认 {state} 且无开仓子单")
            return True
        return False
    total, opened, latest = 0.0, float("inf"), 0.0
    filled_orders = {}
    completed = state != "partially_effective"
    for oid in ids:
        rows = _manual_rows(okx_json("swap", "get", "--instId", inst, "--ordId", oid))
        order = next((r for r in rows or [] if isinstance(r, dict) and str(r.get("ordId")) == oid
                      and r.get("instId") == inst and r.get("posSide") == st["side"]
                      and r.get("side") == ("buy" if st["side"] == "long" else "sell")
                      and r.get("reduceOnly") not in (True, "true")
                      and r.get("algoId") in (None, "", str(st["algo_id"]))), None)
        if not order:
            return False
        status, filled = order.get("state"), _num(order.get("accFillSz"))
        if status not in ("filled", "canceled", "mmp_canceled", "live", "partially_filled") or filled is None or not math.isfinite(filled) or filled < 0:
            return False
        completed = completed and status not in ("live", "partially_filled")
        if not filled:
            if status in ("filled", "partially_filled"):
                return False
            continue
        start = _num(order.get("cTime"))
        end = _num(order.get("fillTime"))
        if not start or not end or end < start:
            return False
        opened, latest, total = min(opened, start), max(latest, end), total + filled
        filled_orders[oid] = (filled, start, end)
    if total:
        pos = positions(inst)
        if pos is None:
            return False
        q = next((p for p in pos if p.get("posSide") == st["side"] and p.get("pos", 0) > 0), None)
        ctime = _num((q or {}).get("cTime"))
        if q and (ctime or 0) <= latest:
            owner = _entry_fills_owner(inst, st["side"], filled_orders, q)
            if owner == "mixed":
                return _mark_mixed(inst, st["side"], ctime) and completed
            if owner != "system" or not _claim_trigger_fill(inst, st, q, total, opened, latest, filled_orders):
                return False
        elif not completed or not _trigger_position_closed(inst, st["side"], opened, latest, total,
                                                           {oid: rec[2] for oid, rec in filled_orders.items()}):
            return False
    if completed:
        log(f"[{inst}] [规则] 触发单 {st['algo_id']} 子单对账完成："
            + (f"已触发成交 {total:g} 张" if total else "关联子单终态零成交"))
    return completed


def _reconcile_trigger(inst, st):
    try:
        if _trigger_is_resolved(inst, st):
            return True
    except Exception:
        pass
    log(f"[{inst}] [规则] 触发单 {st['algo_id']} 终态或仓位归属待核实，保留记录和预留额度，下一轮重查")
    return False


def place_rule_trigger(sym, st, reserved=0.0):
    """新登记的突破单直接挂交易所条件触发单（r2.9）：1H 趋势过滤 → 同一套护栏（总额度算上其他未触发的
    触发单）→ 桥接 --trigger-entry。返回 (algoId, 保证金)；没挂上返回 (None, 0)。"""
    ctx = _rule_order_context(sym, st, "突破单")
    if ctx is None:
        return None, 0.0
    dec, dec_path, tier_label, factor = ctx
    if st.get("trigger_client_id"):
        dec["trigger_client_id"] = st["trigger_client_id"]
    r = guards_and_execute(sym, dec, dec_path, sym["long_margin"] * factor, sym["short_margin"] * factor,
                           tier_label, trigger_entry=True, reserved_margin=reserved, risk_factor=factor)
    if r is None:
        return None, 0.0
    m = re.search(r"TRIGGER_ALGO_ID=(\S+)", r.stdout or "")
    mz = re.search(r'"sz": ([0-9.eE+-]+)', r.stdout or "")
    if m and mz:
        st["sz"] = float(mz.group(1))   # r3.2 审查修正：记下计划张数，成交时核对
    if m and getattr(r, "risk_usdt", None):
        st["risk"] = round(float(r.risk_usdt), 4)   # r3.10：没触发前也算在“在做的单”的风险里
    margin = getattr(r, "new_margin", None) or (sym["long_margin"] if st["side"] == "long" else sym["short_margin"]) * factor
    if st.get("trigger_client_id"):
        # The child's durable exchange receipt survives stdout loss or bridge termination.
        return None, margin if getattr(r, "new_margin", None) else 0.0
    return (m.group(1) if m else None), (margin if m else 0.0)


def register_rule_setups(results, now=None):
    """把本轮 trade 结论登记为待触发的突破单（同一标的新形态覆盖旧的；同一个计划原样保留）。
    有效期按系统和挡位（MARKET_RULES）：币确认单 120 分钟、提前单与 15m 30 分钟；股票 30 分钟。
    新一轮结论不是 trade → 撤掉同一套系统登记的未触发单（r2.6.1）；股票收盘前 1 小时起不登记（r2.7）；
    r2.9 起新登记的直接挂交易所条件触发单，挂不上的退回每轮检查。"""
    now = time.time() if now is None else now
    now_utc = datetime.fromtimestamp(now, timezone.utc)
    try:
        if brooks_rules.range_net_rr_profile_enabled():
            _retire_ineligible_pending()
            return _load_pending()
        pend = _load_pending()
        if any(not _has_trigger(st) and not st.get("market_client_id") and not _poll_ready(st)
               for st in pend.values()):
            raise ValueError("旧轮询记录缺少有效的方向、价位或期限")
    except (OSError, ValueError) as exc:
        log(f"[规则] 无法读取待触发单存档，本轮不登记新计划：{type(exc).__name__}")
        return {}
    range_state = _load_range()
    range_busy = {k for k, v in range_state.items() if v.get("orders") or v.get("filled")}   # r3.1

    def active_now(market):
        """这个市场现在在做的标的（r3.2 审查修正：按内存里的 pend 算，同一轮新登记的也算进去）。"""
        pool = {x["inst"] for x in (POOL_STOCKS if market == "stocks" else POOL_CRYPTO)}
        return ({k for k in pend if k in pool} | {k for k in range_busy if k in pool}
                | {k for k in SYSTEM_POS_INSTS if k in pool})
    for res in results or []:
        plan = res.get("plan") or {}
        sym = POOL_BY_SYMBOL.get(res.get("symbol"))
        if not sym:
            continue
        inst = sym["inst"]
        market = _market_of(sym)
        system = res.get("system") or market        # crypto（1H）/ crypto15 / stocks
        if inst in MANUAL_BUSY:   # r3.1：用户在手动操作这个标的，系统不做
            if inst in pend:
                _drop_pending(pend, inst, "用户在手动操作这个标的")
            continue
        old = pend.get(inst) or {}
        old_system = old.get("system") or market
        if _entry_block_reason(inst, plan.get("tier")):
            old_block = _entry_block_reason(inst, old.get("tier")) if old else None
            if old_block:
                _drop_pending(pend, inst, old_block)
            continue
        if res.get("outcome") != "trade" or not plan:
            # 只撤同一套系统登记的单：1H 的观望不撤 15m 的单，反过来也一样
            if inst in pend and old_system == system:
                log(f"[{inst}] [规则] 新一轮结论为 {res.get('outcome')}（{res.get('reason')}），撤销未触发的突破单")
                _drop_pending(pend, inst, "新一轮结论不是 trade")
            continue
        if inst in range_busy and inst not in pend:
            log(f"[{inst}] [规则] 区间系统正在做这个标的（挂单或持仓），顺势单不登记")
            continue   # r3.1：同一个币同一时间只走一套
        if HOURLY_OF.get(system) and inst in pend and old_system == HOURLY_OF[system]:
            continue   # 同一标的已有 1H 的单：优先 1H，15m 的不登记（币、休市时段的股票都一样）
        if inst not in pend and inst not in SYSTEM_POS_INSTS:
            busy = active_now(market) - {inst}
            if len(busy) >= MAX_SYMBOLS_PER_MARKET:
                log(f"[{inst}] [规则] 已有 {MAX_SYMBOLS_PER_MARKET} 个{'股票' if market == 'stocks' else '币'}在做"
                    "（顺势 + 区间合计上限），本轮不加")
                continue   # r3.2：每个市场最多 3 个标的
            mate = _correlated_busy(sym["symbol"], busy)
            if mate:
                log(f"[{inst}] [规则] 同一相关组的 {mate} 已经在做（同一相关组同时只做一个），本轮不加")
                continue   # r3.2 审查修正：SOXL / TQQQ / NVDA / QQQ 这类同涨同跌的不同时做
        if market == "stocks" and _stock_entries_stopped(system, now_utc):
            why_s = "正股快开始交易（不到 1 小时），休市时段不开新仓" if MARKET_RULES[system].get("closed")                 else "收盘前 1 小时不开新仓"
            log(f"[{inst}] [规则] {why_s}，不登记。")
            _drop_pending(pend, inst, why_s)
            continue
        prof = MARKET_RULES[system]
        tier = plan.get("tier") or "确认"
        minutes = prof["early_minutes"] if tier in ("提前", "试仓") else prof["confirm_minutes"]   # r3.5：试仓有效期同提前单
        same = (old.get("entry") == plan.get("entry_price") and old.get("stop") == plan.get("stop_loss_price")
                and old.get("tier") == tier and not old.get("cancel_reason"))
        if same:
            continue   # 同一个计划：有效期、交易所触发单都原样保留
        if inst in pend and not _drop_pending(pend, inst, "换成新形态"):
            log(f"[{inst}] [规则] 旧触发单没撤掉，本轮不登记新形态（下一轮再撤）")
            continue
        st = {
            "symbol": sym["symbol"], "inst": inst, "market": market, "system": system, "tier": tier,
            "setup": res.get("setup"), "stance": plan.get("stance"),
            "side": "long" if plan.get("order_direction") == "做多" else "short",
            "entry": plan.get("entry_price"), "stop": plan.get("stop_loss_price"),
            "tp1": plan.get("take_profit_price"), "tp2": plan.get("take_profit_price_2"),
            "tp3": plan.get("take_profit_price_3"), "stages": plan.get("stop_stages") or [],   # r3.2 分段
            "runner": plan.get("runner"), "runner_atr": plan.get("runner_atr"),   # r3.26.1（#4）：强趋势末段留尾仓端到端穿进桥接/state
            "pullback": plan.get("pullback"), "breakout_px": plan.get("breakout_px"),   # r3.26（#3）：回踩单先确认突破再等回踩
            "win": plan.get("estimated_win_rate"), "confidence": plan.get("trade_confidence"),
            "cost_win_pct": plan.get("cost_win_pct") or 0.0008,
            "cost_loss_pct": plan.get("cost_loss_pct") or 0.0012,
            "created": round(now, 1), "expires": round(now + minutes * 60, 1), "mode": "poll",
        }
        log(f"[{inst}] [规则] 登记待触发突破单：{prof['label']}-{tier} {res.get('setup')} "
            f"{plan.get('order_direction')} {plan.get('entry_price')}（{minutes} 分钟内有效）")
        if st.get("pullback"):
            # r3.26.1（GPT 复核 #3）：回踩单只走每轮检查，不挂交易所条件触发单——交易所条件单的 triggerPx 就是回踩价，
            # 价格上行到回踩价就触发、做不到"先确认突破 breakout_px、再等回踩到 entry"；放交易所会绕过 r3.26 的突破确认
            # （process_rule_triggers 里才有 broke→回踩的两段逻辑）。
            log(f"[{inst}] [规则] 回踩单只走每轮检查（先确认突破 {st.get('breakout_px')}、再等回踩到 {st['entry']}；交易所条件单做不到）")
        elif RULES_USE_TRIGGER_ORDERS:
            import range_order_intent as intent
            reserved = sum(float(v.get("margin") or 0) for v in pend.values()
                           if _has_trigger(v) or v.get("market_client_id")) + _range_reserved_margin()
            # Establish the primary snapshot before the first SQLite journal exists.
            if not RULES_PENDING_FILE.exists() and not _save_pending(pend):
                log(f"[{inst}] [规则] 首次建账失败，未启动条件单发送")
                continue
            try:
                client = intent.prepare(_trigger_intent_db(), prefix="tg")
            except Exception as exc:
                log(f"[{inst}] [规则] 无法准备发送意图：{type(exc).__name__}，跳过本单")
                continue
            st.update(trigger_client_id=client, mode="trigger_submitting",
                      margin=MAX_TRADE_MARGIN, risk=risk_usdt_for(RISK_REF_FACTOR))
            pend[inst] = st
            if not _save_pending(pend):
                # No child was started. Do not allow a later save to turn this into a polling entry.
                pend.pop(inst, None)
                log(f"[{inst}] [规则] 发单前无法保存趋势条件单与预留额度，跳过本单")
                continue
            algo, margin = None, 0.0
            try:
                algo, margin = place_rule_trigger(sym, st, reserved)
            except Exception as exc:
                log(f"[{inst}] [规则] 条件单提交中断：{type(exc).__name__}；核对持久化发送状态")
            if algo:
                st.update(algo_id=algo, mode="trigger")
            outcome = _recover_trigger_submission(inst, st)
            if outcome == "accepted":
                if margin:
                    st["margin"] = margin
                log(f"[{inst}] [规则] 已核实交易所触发单 {st['algo_id']}（止损 {st['stop']}）")
            elif outcome == "not_sent":
                log(f"[{inst}] [规则] 发送前已停止，改为每轮检查")
            elif outcome == "rejected":
                log(f"[{inst}] [规则] 交易所明确拒绝该客户端条件单，本次不转市价")
                pend.pop(inst, None)
                _save_pending(pend)
                continue
        pend[inst] = st
        _save_pending(pend)   # r3.10 审查修正：每挂一张就存，同一轮后面的单算“在做的单”的风险时看得见它
    _save_pending(pend)
    return pend


def _record_rule_market_fill(inst, st, order, position):
    from pa_agent_bridge_live_soxl import record_plan
    record_plan({"instId": inst, "posSide": st["side"], "entry_price": float(order["avgPx"]),
                 "stop_loss_price": st["stop"], "take_profit_price": st["tp1"],
                 "take_profit_price_2": st.get("tp2"), "take_profit_price_3": st.get("tp3"),
                 "stop_stages": st.get("stages"), "runner": st.get("runner"), "runner_atr": st.get("runner_atr"),
                 "market_order_id": order["ordId"], "ctime": position["cTime"]})


def _entry_fills_owner(inst, side, expected, position):
    """以账户完整成交核实每张开仓单的数量、末次成交时间及本次持仓是否混入其他开仓单。"""
    rows = _manual_rows(okx_json("swap", "fills", "--instId", inst))
    ctime, size = _num(position.get("cTime")), _num(position.get("pos"))
    if rows is None or not ctime or not size or size <= 0:
        return "unknown"
    opened = min(order[1] for order in expected.values())
    acc = math.fsum(order[0] for order in expected.values())
    mixed = ctime < opened or size > acc + 1e-12
    open_side = "buy" if side == "long" else "sell"
    own = {oid: [] for oid in expected}
    closes, timestamps, seen = [], [], set()
    for row in rows:
        if not isinstance(row, dict) or row.get("instId") != inst:
            return "unknown"
        when = _num(row.get("fillTime")) or _num(row.get("ts"))
        if not when:
            return "unknown"
        timestamps.append(when)
        if row.get("posSide") != side or when < min(ctime, opened):
            continue
        trade, order = row.get("tradeId"), str(row.get("ordId") or "")
        qty = _num(row.get("fillSz"))
        if not trade or not order or not qty or qty <= 0 or trade in seen or row.get("side") not in ("buy", "sell"):
            return "unknown"
        seen.add(trade)
        if row["side"] != open_side:
            if when >= ctime:
                closes.append(qty)
            continue
        if order in expected:
            if not expected[order][1] <= when <= expected[order][2]:
                return "unknown"
            own[order].append((when, qty))
        elif when >= ctime:
            mixed = True
    if len(rows) >= 100 and min(timestamps) >= ctime:
        return "unknown"  # the first page could omit a manual fill in the same millisecond
    for oid, fills in own.items():
        qty, _, last = expected[oid]
        if (not fills or max(t for t, _ in fills) != last
                or not math.isclose(math.fsum(n for _, n in fills), qty, rel_tol=1e-13, abs_tol=1e-12)):
            return "unknown"
    if mixed:
        return "mixed"
    if (min(t for fills in own.values() for t, _ in fills) != ctime
            or not math.isclose(acc - math.fsum(closes), size, rel_tol=1e-13, abs_tol=1e-12)):
        return "unknown"
    return "system"


def _reconcile_rule_market(inst, st):
    """Release only a fenced non-send, an explicit zero-fill cancel, or an accounted-for terminal fill."""
    import range_order_intent as intent
    client = st["market_client_id"]
    db = RULES_PENDING_FILE.with_suffix(".market-intents.sqlite3")
    if not db.exists() and st.get("market_send_db"):
        db = Path(st["market_send_db"])  # older snapshots can point at a separately stored journal
    try:
        phase, oid = intent.recover(db, client)
        if phase in ("aborted", "rejected"):
            return True
        if phase not in ("sending", "accepted"):
            return False
        key, value = ("--ordId", oid) if oid else ("--clOrdId", client)
        rows = _manual_rows(okx_json("swap", "get", "--instId", inst, key, value))
        if not rows or len(rows) != 1 or not isinstance(rows[0], dict):
            return False
        order = rows[0]
        actual_id, side = str(order.get("ordId") or ""), st["side"]
        if (not actual_id or (oid and actual_id != oid) or order.get("clOrdId") != client
                or order.get("instId") != inst or order.get("posSide") != side or order.get("ordType") != "market"
                or order.get("side") != ("buy" if side == "long" else "sell")):
            return False
        if not oid:
            intent.settle(db, client, actual_id)
        st["market_order_id"] = actual_id
        status, qty = order.get("state"), _num(order.get("accFillSz"))
        terminal = status in ("filled", "canceled", "mmp_canceled")
        if qty == 0 and status in ("canceled", "mmp_canceled"):
            return True
        if qty is None or qty <= 0 or (not terminal and status != "partially_filled"):
            return False
        opened, last = _num(order.get("cTime")), _num(order.get("fillTime"))
        if not opened or not last or last < opened:
            return False
        current = positions(inst)
        if current is None:
            return False
        same = [q for q in current if q.get("posSide") == side]
        if len(same) > 1:
            return False
        if not same or (_num(same[0].get("cTime")) or 0) > last:
            return terminal and _trigger_position_closed(inst, side, opened, last, qty, {actual_id: last})
        q = same[0]
        owner = _entry_fills_owner(inst, side, {actual_id: (qty, opened, last)}, q)
        if owner == "mixed":
            return _mark_mixed(inst, side, q["cTime"]) and terminal
        if owner != "system" or (_num(order.get("avgPx")) or 0) <= 0:
            return False
        claim = {"acc": qty, "pos": q["pos"], "cTime": q["cTime"]}
        if st.get("market_claim") != claim:
            _record_rule_market_fill(inst, st, order, q)
            if not _mark_owned(inst, side, q["cTime"], "market", sz=q["pos"]):
                return False
            st["market_claim"] = claim
            log(f"[{inst}] [规则] 核实轮询订单 {actual_id} 成交 {qty:g} 张，现仓 {q['pos']:g} 张")
        return terminal
    except Exception as exc:
        log(f"[{inst}] [规则] 轮询市价成交归属待核对：{exc}")
        return False


def execute_rule_setup(sym, st):
    """每轮检查模式的执行（没挂上交易所触发单时）：1H 趋势过滤 → 同一套护栏 → 市价执行。
    仓位（r3.7 起按风险定）：确认单打到止损最多亏总额度的 RISK_PER_TRADE_PCT，提前单 / 15m / 试仓 / 休市股票按档位系数折算；
    记录里的 Tier 为“币-确认”等。"""
    ctx = _rule_order_context(sym, st, "市价单")
    if ctx is None:
        return False
    dec, dec_path, tier_label, factor = ctx
    r = guards_and_execute(sym, dec, dec_path, sym["long_margin"] * factor, sym["short_margin"] * factor,
                           tier_label, force_market=True, risk_factor=factor, rule_market=True,
                           reserved_margin=_range_reserved_margin() + _trigger_reserved_margin()
                           - (float(st.get("margin") or 0) if st.get("market_client_id") else 0))
    return r is not False


def _check_trigger_order(inst, st, sym, now, now_utc):
    """挂了交易所触发单的待触发单：返回 \"keep\" / \"drop\"（已处理完）/ \"changed\"（仍保留但状态变了）。"""
    ids = _pending_trigger_ids(inst)
    prior = st.get("trigger_claim")
    if ids is None:
        # 查询失败：下一轮再看。r3.2 审查修正：但到了该停的时候照样去撤（撤成功说明还没触发；撤不掉留原因下一轮再看）
        if sym and _market_of(sym) == "stocks" and _stock_entries_stopped(st.get("system"), now_utc):
            why = "查不到触发单列表，但已到停止开新仓的时候，照样撤"
            if _cancel_trigger(inst, st, why):
                return "drop"
            st["cancel_reason"] = why
            return "changed"
    if ids is None or str(st["algo_id"]) not in ids:
        if _reconcile_trigger(inst, st):
            return "drop"
        return "changed" if st.get("trigger_claim") != prior else "keep"
    why = st.get("cancel_reason")
    if not why and now > (st.get("expires") or 0):
        why = f"{int(round(((st.get('expires') or 0) - (st.get('created') or 0)) / 60))} 分钟内没有触发，作废"
    if not why and sym and _market_of(sym) == "stocks" and _stock_entries_stopped(st.get("system"), now_utc):
        why = ("正股快开始交易，休市时段的顺势单作废" if MARKET_RULES.get(st.get("system") or "", {}).get("closed")
               else "股票收盘前 1 小时不开新仓，作废")
    if not why:
        live = trade_guard.live_price(inst)
        stop = float(st["stop"])
        if live is not None and ((st["side"] == "long" and live <= stop) or (st["side"] == "short" and live >= stop)):
            why = f"触发前先到止损位（现价 {live}），形态失效"
    if not why:
        return "keep"
    if _cancel_trigger(inst, st, why):
        return "drop"
    st["cancel_reason"] = why
    return "changed"


def _retire_ineligible_pending():
    """先撤已失去资格的旧入场计划，即使本轮熔断检查退回也不让旧单继续在场。"""
    pend = _load_pending()
    changed = False
    for inst, st in list(pend.items()):
        reason = _entry_block_reason(inst, st.get("tier"))
        if reason:
            if not _has_trigger(st) and not st.get("market_client_id"):
                log(f"[{inst}] [规则] 移除本地待触发计划：{reason}")
            _drop_pending(pend, inst, reason)
            changed = True
    if changed:
        _save_pending(pend)


def process_rule_triggers(now=None):
    """每轮检查待触发的突破单。
    挂了交易所触发单的（r2.9）：交易所上没了 → 成交了或被撤，移除；过期 / 股票收盘前 / 触发前先到止损位 → 撤单移除。
    没挂上的（每轮检查模式）：过期 / 先到止损位 / 股票收盘前 → 作废；已触发且没跑远、按现价重算仍值得做
    → 市价执行；跑远了或重算不划算 → 不追。"""
    now = time.time() if now is None else now
    now_utc = datetime.fromtimestamp(now, timezone.utc)
    pend = _load_pending()
    if not pend:
        return
    changed = False
    for inst, st in list(pend.items()):
        if st.get("market_client_id"):
            if _reconcile_rule_market(inst, st):
                pend.pop(inst, None)
            changed = True
            continue
        sym = POOL_BY_SYMBOL.get(st.get("symbol"))
        reason = _entry_block_reason(inst, st.get("tier"))
        if reason:
            _drop_pending(pend, inst, reason)
            changed = True
            continue
        if inst in MANUAL_BUSY:   # r3.1：用户在手动操作这个标的：系统的待触发单撤掉
            log(f"[{inst}] [规则] 用户在手动操作这个标的，撤销系统的待触发突破单")
            changed = True
            if _drop_pending(pend, inst, "用户在手动操作这个标的"):
                continue
            # 撤不掉（可能已经触发成交）：照常走下面的检查，成交了就移除，不让它一直占着额度
        if st.get("trigger_client_id") and not st.get("algo_id"):
            result = _recover_trigger_submission(inst, st)
            changed = True
            if result == "unknown":
                if now > (st.get("expires") or 0):
                    st["cancel_reason"] = "未核实的触发单已过期"
                continue
            if result in ("rejected", "discarded"):
                pend.pop(inst, None)
                continue
        if st.get("algo_id"):
            res = _check_trigger_order(inst, st, sym, now, now_utc)
            if res == "drop":
                pend.pop(inst, None)
            changed = changed or res != "keep"
            continue
        if not _poll_ready(st):
            log(f"[{inst}] [规则] 旧轮询记录缺少有效的方向、价位或期限，保留待核对")
            continue
        drop = None
        if not sym:
            drop = "不在标的池里"
        elif now > (st.get("expires") or 0):
            mins = int(round(((st.get("expires") or 0) - (st.get("created") or 0)) / 60))
            drop = f"{mins} 分钟内没有触发，作废"
        elif _market_of(sym) == "stocks" and _stock_entries_stopped(st.get("system"), now_utc):
            drop = ("正股快开始交易，休市时段的顺势单作废" if MARKET_RULES.get(st.get("system") or "", {}).get("closed")
                    else "股票收盘前 1 小时不开新仓，作废")
        else:
            live = trade_guard.live_price(inst)
            if live is None:
                continue   # 拿不到现价：下一轮再看
            is_long = st["side"] == "long"
            entry, stop = float(st["entry"]), float(st["stop"])
            brk = st.get("breakout_px")
            # r3.26（#3）：回踩单（entry 在突破点内侧）必须先真的突破、再等回踩才入场——原来轮询条件是
            # `live >= entry`，价格上行到回踩价就触发、无需确认突破，与 r3.22"没回踩就不成交、避免追高"的本意相反。
            is_pullback = bool(st.get("pullback")) and brk is not None
            if (is_long and live <= stop) or (not is_long and live >= stop):
                drop = f"触发前先到止损位（现价 {live}），形态失效"
            elif is_pullback and not st.get("broke"):
                if (is_long and live >= float(brk)) or (not is_long and live <= float(brk)):
                    st["broke"] = True   # 已确认突破，等回踩到 entry（本轮不入场）
                    changed = True
                    log(f"[{inst}] [规则] 回踩单已确认突破 {brk}（现价 {live}），等回踩到入场价 {entry}。")
                # 未突破：继续等（没回踩就不成交），本轮不入场
            elif (live <= entry if is_long else live >= entry) if is_pullback else \
                 (live >= entry if is_long else live <= entry):
                from brooks_rules import rule_market_quote_rejection
                drop = rule_market_quote_rejection(is_long, entry, stop, st.get("tp1"), live,
                                                   RULES_MAX_CHASE_R, cost_win_pct=st.get("cost_win_pct"),
                                                   cost_loss_pct=st.get("cost_loss_pct"), min_stop_pct=MIN_RISK_PCT)
                if drop is None:
                    log(f"[{inst}] [规则] 突破单已触发：{st.get('setup')}（{st.get('tier', '确认')}单）"
                        f"入场价 {entry}、现价 {live}，执行。")
                    try:
                        import range_order_intent as intent
                        db = RULES_PENDING_FILE.with_suffix(".market-intents.sqlite3")
                        st.update(market_send_db=str(db), market_client_id=intent.prepare(db, prefix="mk"),
                                  margin=MAX_TRADE_MARGIN, risk=risk_usdt_for(RISK_REF_FACTOR))
                        if not _save_pending(pend):
                            intent.recover(db, st["market_client_id"])
                            return
                        execute_rule_setup(sym, st)
                    except Exception as e:
                        log(f"[{inst}] [规则] 执行异常：{e}")
                    changed = True
                    resolved = st.get("market_client_id") and _reconcile_rule_market(inst, st)
                    if st.get("market_claim"):
                        try:
                            trade_guard._FILLS_CACHE.pop(inst, None)  # our fill is newer than the earlier guard pass
                            trade_guard.attach_missing_oco(inst, sym["lot_sz"], log, tick_sz=sym["tick_sz"])
                        except Exception as exc:
                            log(f"[{inst}] [规则] 已核实市价成交，本轮补保护失败，下轮重试：{exc}")
                    if resolved:
                        drop = "轮询订单已有明确结果"
        if drop:
            log(f"[{inst}] [规则] 待触发突破单移除：{drop}")
            pend.pop(inst, None)
            changed = True
    if changed:
        _save_pending(pend)


def _run_rules_market(market, todo):
    """按一个市场的参数（MARKET_RULES）跑 pa_rules_run.py，结论逐个记日志和 rules_shadow.jsonl。"""
    prof = MARKET_RULES[market]
    if not todo:
        log(f"[规则] {prof.get('name', prof['label'])}：本轮没有要分析的标的。")
        return []
    out = BASE / "rules_out" / f"{market}.json"
    cmd = [str(VENV_PY), "pa_rules_run.py", "--timeframe", prof["timeframe"], "--stance", prof["stance"],
           "--out", str(out)]
    if prof["early_timeframe"]:
        cmd += ["--early-timeframe", prof["early_timeframe"]]
    if prof["trend_timeframe"]:
        cmd += ["--trend-timeframe", prof["trend_timeframe"]]
    cmd += [f"{x['symbol']}:{x['tick_sz']}" for x in todo]
    tf_desc = prof["timeframe"] + (f" + {prof['early_timeframe']} 提前单" if prof["early_timeframe"] else "") \
        + (f"，{prof['trend_timeframe']} 均线定方向" if prof["trend_timeframe"] else "")
    log(f"[规则] {prof.get('name', prof['label'])}（{prof['stance']}档，{tf_desc}）本轮分析 {len(todo)} 个标的："
        f"{[x['symbol'] for x in todo]}（规则引擎，不调用模型" + ("，只记录不下单）" if SIGNAL_SOURCE == "off" else "）"))
    try:
        r = run(cmd, timeout=RULES_TIMEOUT_SEC)
    except Exception as e:
        log(f"[规则] {prof['label']} 运行异常：{e}")
        return []
    if r.returncode != 0:
        log(f"[规则] {prof['label']} 运行失败 rc={r.returncode}：{(r.stdout + r.stderr)[-300:]}")
        return []
    try:
        results = json.loads(out.read_text(encoding="utf-8"))
    except Exception as e:
        log(f"[规则] {prof['label']} 读结果失败：{e}")
        return []
    for res in results:
        res["system"] = market
        res["market"] = "stocks" if market.startswith("stocks") else "crypto"   # r3.2：stocks1h / stocks15 也是股票
        sym = POOL_BY_SYMBOL.get(res.get("symbol")) or {}
        plan = res.get("plan") or {}
        if plan and prof.get("tier") and plan.get("tier") != "试仓":   # r3.5：试仓单保持“试仓”（仓位最小）
            plan["tier"] = prof["tier"]
        if res.get("outcome") == "trade":
            log(f"[{sym.get('inst', res.get('symbol'))}] [规则] {prof['label']}-{plan.get('tier', '确认')} "
                f"{res.get('setup')} {plan.get('order_direction')} 突破单 {plan.get('entry_price')} "
                f"止损 {plan.get('stop_loss_price')} TP1 {plan.get('take_profit_price')} "
                f"TP2 {plan.get('take_profit_price_2')}（胜率 {plan.get('estimated_win_rate')}%，"
                f"扣成本期望 {plan.get('expectancy_r')}R）" + ("——影子单，只记录不下单。" if SIGNAL_SOURCE == "off" else ""))
        else:
            log(f"[{sym.get('inst', res.get('symbol'))}] [规则] {res.get('outcome')}：{res.get('reason')}")
        src = (res.get("trend_ma") or {}).get("src")
        if prof.get("trend_timeframe") == "1d" and src and src != "yahoo":
            log(f"[{sym.get('inst', res.get('symbol'))}] [规则] 日线 520 用的是 {src}（正股历史这一轮拉不到或用了缓存）")
        _append_jsonl(RULES_SHADOW_LOG, {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "epoch": round(time.time(), 1),
            "config_version": CONFIG_VERSION,
            "engine": res.get("engine"),
            "market": res["market"],
            "system": market,
            "stance": res.get("stance"),
            "inst": sym.get("inst"),
            "symbol": res.get("symbol"),
            "outcome": res.get("outcome"),
            "setup": res.get("setup"),
            "reason": res.get("reason"),
            "plan": plan or None,
            "k1_ts": res.get("k1_ts"),
            "checks": res.get("checks"),
            "volume": res.get("volume"),   # r3.1：只记录
        })
    return results


def run_rules_shadow(selected, modes):
    """跑规则引擎（r2.6；r2.7 起币和股票分开跑）：选标与预筛和原来一样（股票按当日选标，币按波动轮换），
    每个市场用自己的参数运行 pa_rules_run.py（不调用模型），结论记 rules_shadow.jsonl。
    只负责“出结论 + 记录”："off" 时到此为止；"rules" 时由调用方把 trade 结论登记为待触发突破单。"""
    results = []
    if brooks_rules.macro_trend_3r_profile_enabled():
        if "stocks" in modes:
            results += _run_rules_market("stocks", symbols_for_pa([x for x in selected if x in POOL_STOCKS]))
        if "crypto" in modes:
            todo = symbols_for_pa(list(POOL_CRYPTO), limit=len(POOL_CRYPTO))
            results += _run_rules_market("crypto4h", todo)
            results += _run_rules_market("crypto", todo)
        return results
    if "stocks" in modes:
        results += _run_rules_market("stocks", symbols_for_pa([x for x in selected if x in POOL_STOCKS]))
    if "crypto" in modes:
        todo = rotate_crypto() if CRYPTO_ROTATE else symbols_for_pa([x for x in selected if x not in POOL_STOCKS])
        results += _run_rules_market("crypto", todo)
        results += _run_rules_market("crypto15", todo)   # r2.8：15m 独立规则（1H 有单时登记阶段优先 1H）
    return results


def run_closed_stock_trend():
    """正股休市时段的股票顺势系统（r3.2）：股票池过波动预筛（连续亏损暂停、15m 波动太小的跳过），按 stocks1h /
    stocks15 两套参数跑规则引擎（不调用模型），结论记 rules_shadow.jsonl，交给 register_rule_setups 登记。"""
    todo = symbols_for_pa(_active(POOL_STOCKS))   # r3.8：只分析能开新仓的
    return _run_rules_market("stocks1h", todo) + _run_rules_market("stocks15", todo)


def _closed_flatten_window(now_utc=None):
    """休市时段股票顺势仓的收尾时段：离正股开始交易不到 RANGE_FLAT_BEFORE_MIN 分钟起，到正股常规时段开盘（09:30）
    为止（平仓失败继续重试；r3.2 审查修正：原来只到盘前开始后 60 分钟，盘前才成交的残留单会漏掉）。"""
    now_utc = now_utc or datetime.now(timezone.utc)
    ok, mins = range_window(now_utc)
    if ok:
        return mins is not None and mins <= RANGE_FLAT_BEFORE_MIN
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/New_York")
        now_et = now_utc.astimezone(tz)
    except Exception:
        return False
    sess = underlying_session(now_et.date(), tz)
    return bool(sess and sess[0] <= now_et and now_et.time() < dtime(9, 30))


def cancel_due_closed_triggers(now_utc=None):
    """休市时段系统的待触发单到了该停的时候就撤（r3.2 审查修正：放在熔断检查之前——熔断了、查不到平仓记录时
    process_rule_triggers 不会跑，单会留到正股开始交易后成交）。撤不掉记下原因，下一轮再撤。"""
    pend = _load_pending()
    changed = False
    for inst, st in list(pend.items()):
        if MARKET_RULES.get(st.get("system") or "", {}).get("closed") and \
                _stock_entries_stopped(st.get("system"), now_utc):
            _drop_pending(pend, inst, "正股快开始交易，休市时段的顺势单撤掉")
            changed = True
    if changed:
        _save_pending(pend)


def flatten_closed_stock_trend(now_utc=None):
    """休市时段开的股票顺势仓不留到正股开始交易（r3.2，同区间系统）：收尾时段里，市价平掉正股不交易时开的系统
    股票仓（区间系统的仓由它自己收尾；正股交易时开的仓、手动仓都不碰）。待触发单由 process_rule_triggers 按
    _stock_entries_stopped 撤。"""
    now_utc = now_utc or datetime.now(timezone.utc)
    if not _closed_flatten_window(now_utc):
        return
    range_insts = set(_load_range())
    for x in POOL_STOCKS:
        inst = x["inst"]
        if inst in range_insts:
            continue
        pos = positions(inst)
        if pos is None:
            log(f"[{inst}] 休市时段顺势仓收尾：查仓位失败，下一轮重试。")
            continue
        for q in pos:
            c = float(q.get("cTime") or 0) / 1000
            if q["pos"] <= 0 or not c:
                continue
            if in_us_session(datetime.fromtimestamp(c, timezone.utc)):
                continue   # 正股常规时段开的仓（交易时段系统的）：不在这里平；休市和盘前盘后开的都是残留，平掉
            if _owner(inst, q) != "system":
                log(f"[{inst}] 休市时段顺势仓收尾：{q['posSide']} 仓不是系统开的（手动单），不平。")
                continue
            log(f"[{inst}] 休市时段顺势仓收尾：{q['posSide']} 仓 {q['pos']} 张（正股快开始交易，不留），市价平掉。")
            trade_guard.close_position_market(inst, q["posSide"], log)


# ── 区间系统（r3.0）──────────────────────────────────────────────────────────────────────────
def _us_trading_day(d):
    return d.weekday() < 5 and d.isoformat() not in US_MARKET_HOLIDAYS


def underlying_session(d, tz):
    """交易日 d 正股的交易时段（盘前开始到盘后结束，美东）：(开始, 结束)；非交易日返回 None。"""
    if not _us_trading_day(d):
        return None
    end = RANGE_UNDERLYING_END_EARLY if d.isoformat() in US_EARLY_CLOSES else RANGE_UNDERLYING_END
    return (datetime(d.year, d.month, d.day, *RANGE_UNDERLYING_START, tzinfo=tz),
            datetime(d.year, d.month, d.day, *end, tzinfo=tz))


def range_window(now_utc=None):
    """区间系统的时段：正股不交易的时候——交易日美东 20:00（提前收盘日 17:00）到下一个交易日 04:00，
    周末和休市日全天。返回 (是否在时段内, 离正股下一次开始交易的分钟数)；时区不可用返回 (False, None)。
    北京时间（冬令时）：交易日 09:00–17:00，周六 09:00 起到周一 17:00。"""
    now_utc = now_utc or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/New_York")
        now_et = now_utc.astimezone(tz)
    except Exception:
        return False, None
    for k in range(15):
        sess = underlying_session(now_et.date() + timedelta(days=k), tz)
        if not sess:
            continue
        start, end = sess
        if start <= now_et < end:
            return False, 0.0
        if start > now_et:   # 换成 UTC 再相减，跨夏令时切换也不差一小时
            return True, (start.astimezone(timezone.utc) - now_utc.astimezone(timezone.utc)).total_seconds() / 60
    return True, None   # 防御：实际碰不到（日历过期时休市日会被当成交易日，3 天内总有工作日）


def range_entries_allowed(now_utc=None):
    """区间系统可以挂新单：在时段内，且离正股开始交易还有 RANGE_NO_NEW_BEFORE_MIN 分钟以上。"""
    ok, mins = range_window(now_utc)
    return bool(ok and mins is not None and mins > RANGE_NO_NEW_BEFORE_MIN)


def range_flatten_due(now_utc=None):
    """区间系统要平仓：离正股开始交易不到 RANGE_FLAT_BEFORE_MIN 分钟，或者正股已经在交易（盘前/正式/盘后）。"""
    ok, mins = range_window(now_utc)
    if not ok:
        return True
    return mins is not None and mins <= RANGE_FLAT_BEFORE_MIN


def _range_market(inst):
    """区间系统里这个标的属于哪个市场：股票合约 stocks / 币 crypto。"""
    return "stocks" if any(x["inst"] == inst for x in POOL_STOCKS) else "crypto"


RANGE_RUNNER_ENABLED = True   # r3.6 区间转趋势：强推时让区间仓的最后三分之一跟着走


def _maybe_release_runner(inst, st, res):
    """拿着区间仓、引擎这一轮看到顺着仓位方向的强推（K 线 + 成交量）时，把 TP3 从对面挂单价挪到边缘外一个区间高度
    （等距目标），真突破后止损挪到突破点往回 10% 高度（防护 protect_profits 做）。每笔仓只做一次。"""
    if not RANGE_RUNNER_ENABLED:
        return
    push = (res or {}).get("push")
    rng = st.get("range") or (res or {}).get("range") or {}
    try:
        hi, lo, h = float(rng.get("high")), float(rng.get("low")), float(rng.get("height"))
    except (TypeError, ValueError):
        return
    if not push or h <= 0:
        return
    try:
        close = float((res or {}).get("k1_close"))
    except (TypeError, ValueError):
        return
    import brooks_rules as br
    tick = next((float(x["tick_sz"]) for x in POOL if x["inst"] == inst), 0.0)
    for side, f in list((st.get("filled") or {}).items()):
        origin = f.get("structure_id")
        if origin != rng.get("structure_id") or origin != ((res or {}).get("range") or {}).get("structure_id"):
            continue   # 新结构的强推不能改旧仓的止损、止盈（含 fixed 与动态模式切换）
        if f.get("runner") or (side == "long") != (push == "bullish"):
            continue
        long = side == "long"
        # r3.6 审查修正：要推到对面边缘附近（收在边缘往里 RANGE_RUNNER_EDGE_FRAC 个区间高度以内或已经在区间外）才放开，
        # 下沿刚成交时的一根放量反弹不算
        if (long and close < hi - br.RANGE_RUNNER_EDGE_FRAC * h) or (not long and close > lo + br.RANGE_RUNNER_EDGE_FRAC * h):
            continue
        tp3 = round_tick(hi + br.RANGE_RUNNER_MM * h if long else lo - br.RANGE_RUNNER_MM * h, tick, up=not long)
        stop = round_tick(hi - br.RANGE_RUNNER_STOP_FRAC * h if long else lo + br.RANGE_RUNNER_STOP_FRAC * h, tick, up=not long)
        edge = hi if long else lo
        try:
            ok = trade_guard.extend_runner(inst, side, tp3, edge, stop, log)
        except Exception as e:
            log(f"[{inst}] [区间] 放开最后三分之一异常：{e}")
            ok = False
        if ok:
            f["runner"] = True
            log(f"[{inst}] [区间] {_SIDE_CN[side]}仓顺着强推（K 线 + 放量）：TP3 挪到 {tp3}（边缘外一个区间高度），"
                f"突破 {edge} 后止损挪到 {stop}，最后三分之一跟着走")


def _range_label(inst):
    return RANGE_TIER_LABEL if _range_market(inst) == "stocks" else RANGE_CRYPTO_TIER_LABEL


class _DegradedRangeState(dict):
    """Last known snapshot. Maintain known exposures; never let it authorize a new entry."""


def _range_intent_db():
    return RANGE_STATE_FILE.with_name(RANGE_STATE_FILE.name + ".intents.sqlite3")


def _range_backup():
    return RANGE_STATE_FILE.with_name(RANGE_STATE_FILE.name + ".lastgood")


def _read_range_snapshot(path):
    from range_order_intent import read_snapshot
    d = read_snapshot(path)
    for st in d.values():   # r3.23：旧状态里 orders[side] 是单 dict，统一成 list（两档）；每档补默认 tier=inner（旧单档）
        if isinstance(st, dict) and isinstance(st.get("orders"), dict):
            fixed = {}
            for s, v in st["orders"].items():
                lst = v if isinstance(v, list) else ([v] if v else [])
                for o in lst:
                    if isinstance(o, dict):
                        o.setdefault("tier", "inner")
                if lst:
                    fixed[s] = lst
            st["orders"] = fixed
    return d


def _load_range():
    try:
        return _read_range_snapshot(RANGE_STATE_FILE)
    except FileNotFoundError:
        if not _range_backup().exists() and not _range_intent_db().exists():
            return {}
        log("[区间] 主状态丢失但存在先前的订单资料；仅用备份维护已有风险，恢复主状态前不开新单")
    except (ValueError, OSError) as e:
        log(f"[区间] 主状态无法读取：{e}；停止新挂单，保持风险防护，不覆盖原文件")
    try:
        return _DegradedRangeState(_read_range_snapshot(_range_backup()))
    except (ValueError, OSError) as e:
        log(f"[区间] 备用状态也不可用：{e}；需核对交易所挂单/成交和恢复主状态")
        return _DegradedRangeState()


def _save_range(state):
    from range_order_intent import write_snapshot
    try:
        data = json.dumps(state, ensure_ascii=False, indent=1, allow_nan=False)
        if isinstance(state, _DegradedRangeState):
            # The unreadable original is evidence; maintain only the recovered copy.
            write_snapshot(_range_backup(), data)
        else:
            write_snapshot(RANGE_STATE_FILE, data)
            write_snapshot(_range_backup(), data)
        return True
    except Exception as e:
        log(f"[区间] 写区间状态失败：{e}")
        return False


def range_order_ids(inst):
    """区间系统在该标的上挂着的单（防护清过期挂单时跳过它们）。"""
    snapshot = _load_range()
    st = snapshot.get(inst) or {}
    keep = set()
    for lst in (st.get("orders") or {}).values():
        for order in lst:
            if order.get("ord_id"):
                keep.add(str(order["ord_id"]))
            elif order.get("client_id"):
                keep.add(f"client:{order['client_id']}")
    if isinstance(snapshot, _DegradedRangeState):
        keep.add("__range_snapshot_unavailable__")
    return keep


def _range_reserved_margin(state=None):
    """区间系统还没成交的挂单将来会占用的保证金（总额度要算上，几张同时成交也不超额）。"""
    state = _load_range() if state is None else state
    return sum(float(o.get("margin") or 0) for st in state.values()
               for lst in (st.get("orders") or {}).values() for o in lst)


def _trigger_reserved_margin():
    """r2.9 还没触发的条件触发单将来会占用的保证金。"""
    return sum(float(v.get("margin") or 0) for v in _load_pending().values()
               if _has_trigger(v) or v.get("market_client_id"))


def _range_foreign(inst, st, held, orders):
    """该标的上有不是区间系统的仓 / 单（比如手动单）：返回 (原因, 要不要撤掉自己的单)；没有返回 (None, False)。
    先对账（_sync_range）再调用：已认领的方向是自己的；同方向有区间单却还没记到成交的，可能是刚成交
    （两次查询之间成交），这一轮先不动、也不撤，下一轮对账再认。"""
    if inst in _load_pending():   # r3.1：顺势系统有待触发的单（交易所条件单不在普通挂单里）
        return "顺势系统有待触发的突破单", True
    for side, lst in st["orders"].items():
        if side not in held:
            for o in lst:
                o.pop("soft_once", None)   # 这个方向已经没有仓了：上次“先不动”的标记作废
    lot = next((float(x.get("lot_sz") or 0) for x in POOL if x["inst"] == inst), 0.0)
    for side, q in held.items():
        if side in st["filled"]:
            continue
        lst = st["orders"].get(side)
        if lst:
            # 同方向有区间单却还没记到成交：当场查这边各档成交量之和（r3.23：两档净成一个仓，按之和判定混仓；
            # r3.1 审查修正：原来一直“先不动”，用户在同方向手动开仓时会拖到区间单成交、两笔并成一笔仓）
            fills = [_order_fill(inst, o.get("ord_id")) for o in lst]
            unknown = any(f is None for f in fills)
            side_fill = sum(f for f in fills if f is not None)
            pos = float(q.get("pos") or 0)
            if not unknown and side_fill <= 0:
                return (f"有不是区间系统开的{_SIDE_CN.get(side, side)}仓（{q['pos']} 张；区间单还没成交，"
                        "这笔仓不是它开的，可能是手动单）"), True
            if not unknown and pos > side_fill + lot + 1e-9:
                return (f"{_SIDE_CN.get(side, side)}方向的仓 {q['pos']} 张比区间单各档成交的 {side_fill} 张多"
                        "（混了别的仓，可能是手动单）"), True
            if unknown and (side_fill <= 0 or pos > side_fill + lot + 1e-9):
                if any(o.get("soft_once") for o in lst):
                    return f"{_SIDE_CN.get(side, side)}方向有仓、两轮都查不清区间单成没成交，按手动单处理", True
                for o in lst:
                    o["soft_once"] = True
                return f"{_SIDE_CN.get(side, side)}方向有仓、查不清区间单成没成交（这一轮先不动）", False
            return f"{_SIDE_CN.get(side, side)}区间单刚成交（下一轮对账认领）", False
        return f"有不是区间系统开的{_SIDE_CN.get(side, side)}仓（{q['pos']} 张，可能是手动单）", True
    ours = {str(o.get("ord_id")) for lst in st["orders"].values() for o in lst}
    from pa_agent_bridge_live_soxl import is_close_order
    for o in orders:
        if is_close_order(o):
            continue   # 止盈挂单跟着仓位走，仓位已经查过
        if str(o.get("ordId")) not in ours:
            return f"有不是区间系统挂的单 {o.get('ordId')} @ {o.get('px')}（可能是手动单）", True
    return None, False


def run_range_rules(market="stocks", record=True, *, observe_only=False):
    """跑区间引擎：股票池（r3.0）或币池（r3.1）全部标的、5m K 线（pa_rules_run.py --range，不调用模型）；
    结论逐个记日志和 rules_shadow.jsonl（system=stocks_range / crypto_range，两头的计划在 plans 里）。"""
    todo = _active(POOL_STOCKS if market == "stocks" else POOL_CRYPTO)   # r3.8：只分析能开新仓的
    system = f"{market}_range"
    out = BASE / "rules_out" / (f"{system}_observe.json" if observe_only else f"{system}.json")
    cmd = [str(VENV_PY), "pa_rules_run.py", "--range", "--timeframe", RANGE_TIMEFRAME, "--out", str(out)]
    if observe_only:
        if not todo:
            return []
        cmd += ["--range-mode", "structure", "--range-observe-only"]
    elif brooks_rules.range_net_rr_profile_enabled():
        cmd += ["--range-mode", "structure"]
    cmd += [f"{x['symbol']}:{x['tick_sz']}" for x in todo]
    if observe_only:
        log(f"[区间观察] 更新 {len(todo)} 个{market}标的的 {RANGE_TIMEFRAME} 结构检查点")
    else:
        name = "股票区间系统（正股不交易时段" if market == "stocks" else "币区间系统（24 小时"
        log(f"[区间] {name}，{RANGE_TIMEFRAME}）本轮分析 {len(todo)} 个标的："
            f"{[x['symbol'] for x in todo]}（规则引擎，不调用模型）")
    try:
        r = run(cmd, timeout=RULES_TIMEOUT_SEC)
    except Exception as e:
        log(f"[区间] 运行异常：{e}")
        return []
    if r.returncode != 0:
        details = r.stderr if observe_only else r.stdout + r.stderr
        log(f"[区间] 运行失败 rc={r.returncode}：{details[-300:]}")
        return []
    if observe_only:
        return []   # 观察结果只用于检查点，绝不读成交易计划或写入交易记录
    try:
        results = json.loads(out.read_text(encoding="utf-8"))
    except Exception as e:
        log(f"[区间] 读结果失败：{e}")
        return []
    for res in results:
        res["system"], res["market"] = system, market
        sym = POOL_BY_SYMBOL.get(res.get("symbol")) or {}
        inst = sym.get("inst", res.get("symbol"))
        log(f"[{inst}] [区间] {res.get('outcome')}：{res.get('reason')}")
        if not record:
            continue
        _append_jsonl(RULES_SHADOW_LOG, {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": round(time.time(), 1),
            "config_version": CONFIG_VERSION, "engine": res.get("engine"), "market": market,
            "system": system, "stance": "区间", "inst": sym.get("inst"), "symbol": res.get("symbol"),
            "outcome": res.get("outcome"), "setup": res.get("setup"), "reason": res.get("reason"),
            "plan": None, "plans": res.get("plans") or None, "range": res.get("range"),
            "k1_ts": res.get("k1_ts"), "checks": res.get("checks"), "volume": res.get("volume"),
        })
    return results


def _structure_range_enabled():
    from brooks_rules import DEFAULT_RANGE_MODE
    return brooks_rules.range_net_rr_profile_enabled() or os.environ.get("PA_RANGE_MODE", DEFAULT_RANGE_MODE) == "structure"


def _observe_stock_ranges_if_due(started_at):
    """股票区间不开新仓时，在整点首轮更新结构检查点。"""
    if (not RANGE_ENABLED or SIGNAL_SOURCE != "rules" or started_at.minute >= 5
            or not _structure_range_enabled()):
        return
    try:
        run_range_rules("stocks", record=False, observe_only=True)
    except Exception as e:
        log(f"[区间观察] 更新股票检查点异常：{e}")


def _range_decision_file(sym, plan):
    """写桥接认得的决策文件（同规则单）；失败返回 None。"""
    dec = {"order_type": "区间单", "order_direction": plan["order_direction"],
           "range_client_id": plan.get("range_client_id"),
           "setup": "区间", "range_tier": plan.get("range_tier"),   # A3 前置 + r3.23 两档：区间 setup + 内 / 边缘档
           "entry_price": plan["entry_price"], "stop_loss_price": plan["stop_loss_price"],
           "take_profit_price": plan["take_profit_price"], "take_profit_price_2": plan.get("take_profit_price_2"),
           "take_profit_price_3": plan.get("take_profit_price_3"), "stop_stages": plan.get("stop_stages") or [],
           "trade_confidence": plan.get("trade_confidence") or 60, "estimated_win_rate": plan.get("estimated_win_rate"),
           "cost_loss_pct": plan.get("cost_loss_pct")}   # r3.7
    if brooks_rules.range_net_rr_profile_enabled():
        dec.update(entry_profile=plan.get("entry_profile"), structure_id=plan.get("structure_id"),
                   cost_win_pct=plan.get("cost_win_pct"))
    dec_path = BASE / f"headless_out_{sym['symbol'].lower()}_range" / "decision_summary.json"
    try:
        dec_path.parent.mkdir(parents=True, exist_ok=True)
        dec_path.write_text(json.dumps({"symbol": sym["symbol"], "source": "brooks_rules_range", "setup": "区间",
                                        "tier": _range_label(sym["inst"]),
                                        "stage2_terminal": {"outcome": "trade", "node_id": "range"},
                                        "stage2_decision": dec}, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        log(f"[{sym['inst']}] {_range_label(sym['inst'])}：写决策文件失败 {e}，不挂单。")
        return None
    return dec, dec_path


def place_range_order(sym, plan, reserved=0.0, weight=1.0):
    """挂一张区间单：同一套护栏（总额度算上还没成交的区间单和触发单；已有反向仓是计划中的反手，不按对冲处理）
    → 桥接 --range-entry（只做挂单 + 附带止损）。返回 (ordId, 保证金)；没挂上返回 (None, 0)。
    r3.23：weight = 这一档占 RANGE_MARGIN_FACTOR 的比例（内档 1.0 整仓、边缘档 RANGE_EDGE_TIER_WEIGHT 半仓加码）。"""
    ctx = _range_decision_file(sym, plan)
    if ctx is None:
        return None, 0.0
    dec, dec_path = ctx
    factor = RANGE_MARGIN_FACTOR * weight
    lm, sm = sym["long_margin"] * factor, sym["short_margin"] * factor
    r = guards_and_execute(sym, dec, dec_path, lm, sm, _range_label(sym["inst"]), range_entry=True,
                           reserved_margin=reserved, risk_factor=factor)
    if r is None:
        return None, 0.0
    m = re.search(r"RANGE_ORD_ID=(\S+)", r.stdout or "")
    if m and getattr(r, "risk_usdt", None):
        plan["risk_usdt"] = round(float(r.risk_usdt), 4)   # r3.10：调用方记进区间挂单，算在做的单的风险
    margin = getattr(r, "new_margin", None) or (lm if plan["order_direction"] == "做多" else sm)
    return (m.group(1) if m else None), (margin if m else 0.0)


def _cancel_range_order(inst, o, why):
    """撤一张区间单；撤成功返回 True。撤不掉（可能刚成交 / 已不在）返回 False，交给下一轮对账。"""
    oid = (o or {}).get("ord_id")
    if not oid:
        return True
    try:
        r = run(["okx", "--profile", _okx_profile(), "swap", "cancel", "--instId", inst, "--ordId", str(oid)], timeout=60)
        ok = r.returncode == 0
    except Exception as e:
        log(f"[{inst}] [区间] 撤区间单 {oid} 异常：{e}")
        ok = False
    log(f"[{inst}] [区间] 撤区间单 {oid} @ {o.get('px')}（{why}）" + ("" if ok else "：没撤成，下一轮对账"))
    return ok


def _order_detail(inst, oid):
    try:
        d = okx_json("swap", "get", "--instId", inst, "--ordId", str(oid))
    except Exception:
        return None
    rows = d if isinstance(d, list) else ((d.get("data") or []) if isinstance(d, dict) else [])
    if not rows or not isinstance(rows[0], dict) or str(rows[0].get("ordId") or oid) != str(oid):
        return None
    return rows[0]


def _order_fill(inst, oid):
    row = _order_detail(inst, oid)
    if row is None or not oid or str(row.get("ordId") or "") != str(oid):
        return None
    return _range_cumulative_fill(row)


def _range_cumulative_fill(row):
    qty = _num(row.get("accFillSz"))
    return qty if qty is not None and qty >= 0 else None


def _terminal_structure_fill(inst, order):
    """用同一条终态回报同时确认 ordId 和累计成交量，并保存最后成交时间供持仓延迟对账。"""
    oid = order.get("ord_id")
    row = _order_detail(inst, oid)
    if not row or str(row.get("ordId")) != str(oid) or row.get("state") not in ("canceled", "filled", "mmp_canceled"):
        return None
    try:
        fill = float(row["accFillSz"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(fill) or fill < 0 or (row["state"] == "filled" and not fill):
        return None
    if fill and row.get("fillTime"):
        order["last_fill_ms"] = row["fillTime"]
    return fill


def _resolve_range_intent(inst, order, live=()):
    """Return known / absent / unknown for the durable per-order send fence."""
    import range_order_intent as intent
    client = order["client_id"]
    phase, oid = "unknown", None
    try:
        phase, oid = intent.recover(_range_intent_db(), client)
    except Exception as e:
        # A matching venue order is still authoritative if the local send fence was damaged.
        log(f"[{inst}] [区间] 发送账本无法读取 {client}：{e}；按交易所客户端订单号核查")
    try:
        if phase in ("aborted", "rejected"):
            return "absent"
        if not oid:
            match = next((row for row in live if row.get("instId") == inst
                          and row.get("clOrdId") == client and row.get("ordId")), None)
            if match is None:
                response = okx_json("swap", "get", "--instId", inst, "--clOrdId", client)
                rows = response if isinstance(response, list) else (
                    response.get("data") or [] if isinstance(response, dict) and response.get("code", "0") == "0" else [])
                match = next((row for row in rows if isinstance(row, dict) and row.get("instId") == inst
                              and row.get("clOrdId") == client and row.get("ordId")), None)
            if match:
                oid = str(match["ordId"])
                try:
                    intent.settle(_range_intent_db(), client, oid)
                except Exception as e:
                    log(f"[{inst}] [区间] 已确认交易所订单 {oid}，发送账本回填失败：{e}；保留对应订单号")
        if oid:
            order["ord_id"] = str(oid)
            return "known"
    except Exception as e:
        log(f"[{inst}] [区间] 查询发送意图 {client} 失败：{e}")
    log(f"[{inst}] [区间] 订单 {client} 回报待核；保留预留并停止本标的新挂单，按 clOrdId 核查交易所订单/成交")
    return "unknown"


def _needs_structure_reconciliation(order):
    # 每轮防护先于本轮结构识别运行。首次启用时，旧版挂单尚无 ID，也必须等交易所终态。
    return bool(order.get("client_id") or order.get("structure_id") or order.get("retiring_structure")
                or order.get("retiring_entry") or _structure_range_enabled())


def _structure_fill_closed(inst, side, order):
    """持仓快照没看到成交时，只有交易所全平记录跨过该笔成交时间才确认已平。"""
    try:
        filled_at = int(order.get("last_fill_ms") or 0)
        return bool(filled_at) and any(
            row.get("instId") == inst and row.get("posSide") == side and row.get("mgnMode") == "isolated"
            and str(row.get("type")) in ("2", "3", "6")
            and int(row.get("cTime") or 0) > 0 and int(row["cTime"]) <= filled_at <= int(row.get("uTime") or 0)
            for row in trade_guard._recent_history_rows() or [])
    except (TypeError, ValueError):
        return False


_ORDER_LIVE_STATES = {"live", "partially_filled"}   # r3.26（#2）：OKX 订单"还没终态"的状态

def _order_state(inst, oid):
    """一张单当前的 OKX 状态（okx swap get 的 state）；查询失败 / 查不到返回 None。
    r3.26（#2）：撤单"受理成功"不等于终态，释放预留前用它确认订单不是还 live/部分成交。"""
    return (_order_detail(inst, oid) or {}).get("state") or None


def _opened_after(q, rec):
    """这笔仓是不是在区间单挂出之后开的（开仓时间 ≥ 挂单时间 − 1 分钟）；缺数据时按是。"""
    placed = (rec or {}).get("placed") or (rec or {}).get("at")
    c_time = (q or {}).get("cTime")
    if not placed or not c_time:
        return True
    return float(c_time) >= float(placed) * 1000 - 60000


_TIER_CN = {"inner": "内档", "edge": "边缘档"}


def _tier_cn(o):
    return _TIER_CN.get((o or {}).get("tier"), "")


def _orders_fill(inst, orders):
    """该边各档到目前为止的成交量之和，以及有没有查不清的档（r3.23：两档净成一个仓，按之和认）。"""
    total, unknown = 0.0, False
    for o in orders:
        f = _order_fill(inst, o.get("ord_id"))
        if f is None:
            unknown = True
        else:
            total += float(f)
    return total, unknown


def _remove_order(st, side, o):
    """把某一档从该边的 orders list 里拿掉（按 ord_id）；该边空了就删键。"""
    key = "ord_id" if o.get("ord_id") else "client_id"
    lst = [x for x in (st.get("orders") or {}).get(side, []) if x.get(key) != o.get(key)]
    if lst:
        st["orders"][side] = lst
    else:
        st.get("orders", {}).pop(side, None)


def _claim(inst, st, side, side_fill, ref, q, now):
    """认领一笔区间仓成交（r3.23 按该边各档成交量之和认）：side_fill = 该边已知成交量之和（None = 含查不清的档、
    跳过混仓校验）；ref = 代表这笔仓的那档单（记它的入场价 / 止损）。仓位比各档成交之和多一手以上 = 混了别的仓
    （比如手动单），不认领，返回 'mixed'；查不清返回 'defer'；认下返回 'ok'。filled 每边仍是单条（仓位级）。"""
    strict = _needs_structure_reconciliation(ref)
    if strict and (side_fill is None or side_fill <= 0):
        log(f"[{inst}] [区间] 同侧各档累计成交量尚未核实，保留记录并等待对账")
        return "defer"
    lot = next((float(x.get("lot_sz") or 0) for x in POOL if x["inst"] == inst), 0.0)
    tolerance = (0 if strict else lot) + 1e-9
    if q and side_fill and float(q.get("pos") or 0) > float(side_fill) + tolerance:
        fresh, unknown = _orders_fill(inst, st["orders"].get(side) or [])   # 用最新各档成交之和复查
        if unknown:   # 有档查不清：不下结论，下一轮再认（r3.1 复审修正：自己的仓不能永远没人管）
            log(f"[{inst}] [区间] {_SIDE_CN[side]}仓比各档成交之和大、有档查不清，下一轮再认")
            return "defer"
        if float(q.get("pos") or 0) > fresh + tolerance:
            log(f"[{inst}] [区间] {_SIDE_CN[side]}仓 {q['pos']} 张比区间单各档成交的 {fresh} 张多"
                "（混了别的仓，可能是手动单）：不认领，按手动单处理不碰；区间系统撤出这个标的")
            _mark_mixed(inst, side, q.get("cTime"))
            st["withdraw"] = True
            return "mixed"
    c_time = (q or {}).get("cTime")
    st["filled"][side] = {"at": round(now, 1), "entry": ref.get("px"), "sl": ref.get("sl"),
                          "ord_id": ref.get("ord_id"), "placed": ref.get("placed"), "cTime": c_time}
    if ref.get("structure_id"):
        st["filled"][side]["structure_id"] = ref["structure_id"]
    if c_time:
        _mark_owned(inst, side, c_time, "range")
    log(f"[{inst}] [区间] {_SIDE_CN[side]}单成交 @ {ref.get('px')}（{_tier_cn(ref)}，止损 {ref.get('sl')} 已附带，止盈由防护按计划挂）")
    return "ok"


def _sync_range(inst, st, now):
    """对账一个标的的区间单（先查挂单、再查持仓）：认领成交（单子没了查最终成交量，成交过就认；部分成交也认）；
    确认没成交就不在了的单拿掉（查不到最终状态先留着，3 轮还查不到才按有没有同方向新仓判断）；已认领的方向
    仓没了 = 已平，开仓时间变了 = 原来那笔已平、现在的不是区间系统开的，都不再认领。
    返回 (持仓 {方向: 行}, 挂单列表)；查询失败返回 None（本轮不动这个标的）。"""
    st.setdefault("orders", {})
    st.setdefault("filled", {})
    orders = trade_guard.open_orders(inst)
    pos = positions(inst)
    if orders is None or pos is None:
        log(f"[{inst}] [区间] 查挂单/持仓失败，本轮不动区间单。")
        return None
    live = {str(o.get("ordId")): o for o in orders}
    held = {q["posSide"]: q for q in pos if q["pos"] > 0}
    for side in list(st["orders"]):
        lst = st["orders"][side]
        earliest = min(lst, key=lambda o: float(o.get("placed") or 0)) if lst else None
        q = held.get(side) if _opened_after(held.get(side), earliest) else None
        side_fill, guessed, resting, ref = 0.0, False, [], None
        incomplete = False
        for o in lst:
            if o.get("client_id") and not o.get("ord_id"):
                outcome = _resolve_range_intent(inst, o, orders)
                if outcome != "known":
                    if outcome == "unknown":
                        incomplete = True
                        resting.append(o)
                    continue
            row = live.get(str(o.get("ord_id")))
            if row is not None:
                part = _range_cumulative_fill(row)
                if part is None:
                    incomplete = incomplete or _needs_structure_reconciliation(o)
                elif part > 0:
                    side_fill += part
                    ref = ref or o
                resting.append(o)   # 还挂着（可能部分成交），剩下的继续挂
                continue
            if _needs_structure_reconciliation(o):
                fill = _terminal_structure_fill(inst, o)
                if fill is None or (fill > 0 and not q and not _structure_fill_closed(inst, side, o)):
                    incomplete = True
                    resting.append(o)   # 即使订单列表暂缺，也不能靠重试次数释放结构挂单的预留
                    continue
            else:
                fill = _order_fill(inst, o.get("ord_id"))
            if fill is None:
                o["gone_checks"] = int(o.get("gone_checks") or 0) + 1
                if o["gone_checks"] < 3:
                    log(f"[{inst}] [区间] {_SIDE_CN[side]}{_tier_cn(o)} {o.get('ord_id')} 不在挂单里、查不到最终状态，下一轮再查")
                    resting.append(o)
                    continue
                fill = 1.0 if (q and side_fill <= 0) else 0.0   # 连查 3 轮：有仓且别的档没解释这个仓就按成交认（宁可多管）
                guessed = guessed or fill > 0
            if fill > 0:
                side_fill += fill
                ref = ref or o
            else:
                log(f"[{inst}] [区间] {_SIDE_CN[side]}{_tier_cn(o)} {o.get('ord_id')} 没成交就不在了（只做挂单被拒或已撤），下一轮重挂")
            # 这一档已不在挂单里、且成交量已定：不再留在 resting（从该边 list 拿掉）
        if side_fill > 0 and side not in st["filled"] and ref is not None and q:
            if incomplete or _claim(inst, st, side, None if guessed else side_fill, ref, q, now) == "defer":
                continue   # 下一轮再认：各档记录原样留着（不动 st["orders"][side]）
        if resting:
            st["orders"][side] = resting
        else:
            st["orders"].pop(side, None)
    for side, f in list(st["filled"].items()):
        q = held.get(side)
        if not q:
            log(f"[{inst}] [区间] {_SIDE_CN[side]}仓已平（止盈或止损）")
            st["filled"].pop(side, None)
        elif f.get("cTime") and q.get("cTime") and abs(float(q["cTime"]) - float(f["cTime"])) > 5000:
            log(f"[{inst}] [区间] {_SIDE_CN[side]}仓的开仓时间变了（原来那笔已平，现在这笔不是区间系统开的），不再管")
            st["filled"].pop(side, None)
        elif not f.get("cTime") and q.get("cTime") and _opened_after(q, f):
            f["cTime"] = q["cTime"]   # 认领时还没看到仓位：第一次看到时补上开仓时间
            _mark_owned(inst, side, q["cTime"], "range")
    _withdraw_if_flagged(inst, st, now)
    return held, orders


def _withdraw_if_flagged(inst, st, now):
    """认领时发现混了手动单：撤出这个标的——剩下的区间单全撤，免得继续并进去（r3.1 复审修正：任何地方发现都当场撤）。"""
    if not st.get("withdraw"):
        return
    for side in list(st.get("orders") or {}):
        for o in list(st["orders"].get(side) or []):
            _drop_range_order(inst, st, side, o, "仓位混了别的仓，区间系统撤出这个标的", now)
    st.pop("withdraw", None)


def _drop_range_order(inst, st, side, o, why, now):
    """撤该边某一档区间单并结清：撤成功后查成交——这一档成交过就按「该边各档成交之和」认领（剩下的已撤），
    查不到就先留着下一轮对账再认。返回这一档是否已从记录里拿掉。"""
    if o.get("client_id") and not o.get("ord_id"):
        outcome = _resolve_range_intent(inst, o)
        if outcome == "absent":
            _remove_order(st, side, o)
            return True
        if outcome == "unknown":
            return False
    if not _cancel_range_order(inst, o, why):
        return False   # 没撤成（可能刚好成交了）：留着，下一轮对账认领
    oid = o.get("ord_id")
    structural = _needs_structure_reconciliation(o)
    if structural:
        fill = _terminal_structure_fill(inst, o)
        if fill is None:
            o["canceling"] = round(now, 1)
            return False
    else:
        state = _order_state(inst, oid)
        if state is None or state in _ORDER_LIVE_STATES:
            o["canceling"] = round(now, 1)
            return False
        fill = _order_fill(inst, oid)
    if fill is None:
        o["gone_checks"] = int(o.get("gone_checks") or 0)
        return False   # 终态但查不到成交量：留着，下一轮对账
    if fill > 0 and side not in st["filled"]:
        q = next((x for x in (positions(inst) or []) if x["posSide"] == side and x["pos"] > 0), None)
        if structural and (not q or not _opened_after(q, o)):
            if not _structure_fill_closed(inst, side, o):
                return False   # 成交量已到、仓位还没到：旧结构记录留给下一轮，防止重开
            _remove_order(st, side, o)
            return True
        side_fill, unknown = _orders_fill(inst, st["orders"].get(side) or [])   # 含这一档（已撤仍查得到成交）
        if unknown or side_fill <= 0:
            log(f"[{inst}] [区间] 撤单时同侧各档累计成交量尚未核实，保留记录并等待对账")
            return False
        if _claim(inst, st, side, side_fill, o,
                  q if _opened_after(q, o) else None, now) == "defer":
            return False   # 下一轮对账再认：这一档记录留着（它已不在挂单里）
    _remove_order(st, side, o)
    return True


def _drop_side_orders(inst, st, why, now, sides=None):
    """撤掉该标的（指定方向或全部方向）还挂着的各档区间单（r3.23：每边可有两档）。"""
    for side in (sides if sides is not None else list(st.get("orders") or {})):
        for o in list((st.get("orders") or {}).get(side) or []):
            _drop_range_order(inst, st, side, o, why, now)


def _preempt_quota_for(inst, needed, best_e_new, state, now):
    """r3.25 额度抢占（撤旧换新）：inst 本轮要挂区间单、要 needed 保证金、期望 best_e_new（R），但额度被别的标的
    挂着没成交的旧区间单占住时，撤掉期望更低、挂够久、且记录了期望的旧区间单腾额度。返回腾出的保证金合计。
    只动区间挂单、不动触发单和已成交仓；保守起见判定剩余额度时不减已成交仓（只在挂单本身占满额度时才抢占）。"""
    if not QUOTA_PREEMPT_ENABLED or needed <= 0:
        return 0.0
    free = total_margin() - _range_reserved_margin(state) - _trigger_reserved_margin()
    shortfall = needed - free
    if shortfall <= 0:
        return 0.0
    cands = []
    for oi, st2 in state.items():
        if oi == inst:
            continue   # 不抢自己（同标的各档由 _place_range_sides 自己管）
        filled_sides = set(st2.get("filled") or {})
        for side, lst in (st2.get("orders") or {}).items():
            if side in filled_sides:
                continue   # 这一档在给已成交仓加码（边缘档），不撤
            for o in lst:
                age = now - float(o.get("placed") or 0)
                if age < QUOTA_PREEMPT_MIN_AGE_MIN * 60:
                    continue   # 主判据：挂得还不够久——避免 churn 和"刚要成交就被撤"的竞态
                exp = o.get("exp")
                if exp is not None and best_e_new is not None \
                        and float(exp) > best_e_new + QUOTA_PREEMPT_MIN_EXP_GAP:
                    continue   # 期望护栏：旧单明显更优，不撤（拿不到期望的按"挂得久"处理，可撤）
                cands.append((age, float(exp) if exp is not None else -9.0, oi, st2, side, o))
    cands.sort(key=lambda c: (-c[0], c[1]))   # 挂得最久的先撤（主）；同龄期望低的先撤（次）
    freed = 0.0
    for age, exp, oi, st2, side, o in cands:
        if freed >= shortfall:
            break
        m = float(o.get("margin") or 0)
        # 埋点（#5）：每对新旧候选记期望差 / 挂单时长 / 保证金（撤挂成本），供后续用真实数据把门槛调准
        log(f"[{inst}] [区间] 额度抢占候选：撤 {oi} {_SIDE_CN.get(side, side)}档"
            f"（期望 {exp:+.2f}R、已挂 {int(age / 60)} 分钟、保证金 {m:.2f}）"
            f"给本标的新信号（期望 {('%+.2f' % best_e_new) if best_e_new is not None else '?'}R）腾额度")
        why = f"额度抢占：{inst} 新区间信号更优/更新，撤挂得久的旧单（期望 {exp:+.2f}R、已挂 {int(age / 60)} 分钟）腾额度"
        if _drop_range_order(oi, st2, side, o, why, now):   # 撤交易所 + 查成交认领 + 同步 state（撤前成交了就认领、不计入腾出）
            freed += m
            if not (st2.get("orders") or st2.get("filled")):
                state.pop(oi, None)
    if freed > 0:
        log(f"[{inst}] [区间] 额度抢占：撤掉别的标的共 {freed:.2f} 保证金的旧区间单（挂得久为主、期望护栏），腾额度")
    return freed


def _place_range_sides(sym, st, plans, rng, state, now):
    """按本轮计划补齐两头各档的挂单（r3.23 每边最多两档：内档 15% + 边缘档 8%）：已经拿着的方向不再动那边
    （内档成交后边缘档照旧挂着等加码，留给 TP1 成交 / 超时 / 收尾去撤）；同一区间、同一档原样保留；区间移动超过
    高度的 RANGE_REPRICE_FRAC 撤了重挂；本轮该边 / 该档没有计划就撤掉。每挂一张就存一次状态。"""
    inst = sym["inst"]
    height = float((rng or {}).get("height") or 0)
    if isinstance(state, _DegradedRangeState) or any(
            o.get("client_id") and not o.get("ord_id") for lst in st["orders"].values() for o in lst):
        return
    structure_id = (rng or {}).get("structure_id")
    range_only = brooks_rules.range_net_rr_profile_enabled()
    pending_replacement = False
    plans = plans or {}
    want = {s: {p["range_tier"] for p in (plans.get(s) or [])} for s in ("long", "short")}
    # r3.14（用户 2026-11-30“两边同时挂单”）：先撤后挂——只撤本轮这一边 / 这一档没有计划的挂单（朝某一边的强推 /
    # 放量冲边或某档扣成本期望不为正时被过滤掉）。不再因为拿着另一个方向的仓就撤这一边：两头都挂，到边缘反手。
    for side in ("long", "short"):
        if st.get("withdraw"):
            break
        for o in list(st["orders"].get(side) or []):
            excluded = range_only and o.get("tier") not in want[side]
            if excluded or o.get("structure_id") != structure_id or o.get("retiring_structure"):
                if not o.get("retiring_structure"):
                    o["retiring_structure"] = True
                    if not _save_range(state):   # 先落盘，进程若在撤单回报前重启，旧版无 ID 订单仍会严格对账
                        o.pop("retiring_structure")
                        return
                reason = "这一档本轮不符合区间入场条件" if excluded else "区间结构已更换"
                if not _drop_range_order(inst, st, side, o, reason, now):
                    pending_replacement = True
            elif side not in st["filled"] and o.get("tier") not in want[side]:
                _drop_range_order(inst, st, side, o, "这一档本轮不挂（强推 / 放量冲边或扣成本期望不为正）", now)
    if pending_replacement:
        return   # 任一旧结构入场单还可能成交，所有新结构档位等对账后再挂
    for side in ("long", "short"):
        if st.get("withdraw"):
            break   # 发现混了手动单：这个标的不再挂新单
        if side in st["filled"]:
            continue   # 已经拿着这个方向：等它止盈 / 止损（两档净成的仓）；边缘档留着加码
        # r3.14：两头各自独立挂——不再因为拿着另一个方向的仓、或另一边还挂着单就跳过这一边（去掉 r3.2 单向约束）。
        # r3.23：每边再逐档挂（内档整仓、边缘档半仓加码）。同向已有仓 / 挂单仍由 guards_and_execute 各自去重。
        for plan in (plans.get(side) or []):
            if st.get("withdraw"):
                break
            tier = plan["range_tier"]
            o = next((x for x in (st["orders"].get(side) or []) if x.get("tier") == tier), None)
            if o:
                if abs(float(o.get("px") or 0) - float(plan["entry_price"])) <= RANGE_REPRICE_FRAC * height + 1e-12:
                    continue   # 同一个区间、同一档：原样保留
                if not _drop_range_order(inst, st, side, o, f"区间移动：{_tier_cn(o)} {o.get('px')} → {plan['entry_price']}", now):
                    continue
                if st.get("withdraw"):
                    break   # 撤单时发现混了手动单：这个标的不再挂新单
                if side in st["filled"]:
                    break   # 撤之前已部分成交并认领：这个方向不再挂
            reserved = _range_reserved_margin(state) + _trigger_reserved_margin()
            weight = 1.0 if tier == "inner" else RANGE_EDGE_TIER_WEIGHT
            import range_order_intent as intent
            if not RANGE_STATE_FILE.exists() and not _save_range(state):
                return
            client = intent.prepare(_range_intent_db())
            record = {"client_id": client, "tier": tier, "px": plan["entry_price"],
                      "sl": plan["stop_loss_price"], "tp1": plan["take_profit_price"],
                      "tp2": plan.get("take_profit_price_2"), "margin": MAX_TRADE_MARGIN,
                      "risk": risk_usdt_for(RANGE_MARGIN_FACTOR * weight), "exp": plan.get("expectancy_r"),
                      "placed": round(now, 1)}
            if structure_id:
                record["structure_id"] = structure_id
            if range_only:
                record["entry_profile"] = plan["entry_profile"]
            st["orders"].setdefault(side, []).append(record)
            if not _save_range(state):
                # The bridge has never been called. No exchange action to retry.
                intent.recover(_range_intent_db(), client)
                st["orders"][side].remove(record)
                if not st["orders"][side]:
                    st["orders"].pop(side)
                return
            plan = dict(plan, range_client_id=client)
            if range_only:
                plan["structure_id"] = structure_id
            try:
                oid, margin = place_range_order(sym, plan, reserved, weight)
            except Exception as e:
                log(f"[{inst}] [区间] 挂单异常：{e}")
                oid, margin = None, 0.0
            if oid:
                record.update({"ord_id": str(oid), "margin": margin, "risk": plan.get("risk_usdt") or record["risk"]})
                if not _save_range(state):
                    return   # the durable client ID still recovers the accepted order
                log(f"[{inst}] [区间] 已挂{_SIDE_CN[side]}{_TIER_CN[tier]} {oid} @ {plan['entry_price']}（只做挂单，"
                    f"附带止损 {plan['stop_loss_price']}；TP1 {plan['take_profit_price']}，TP2 {plan.get('take_profit_price_2')}）")
            else:
                outcome = _resolve_range_intent(inst, record)
                if outcome == "absent":
                    st["orders"][side].remove(record)
                    if not st["orders"][side]:
                        st["orders"].pop(side)
                if not _save_range(state) or outcome == "unknown":
                    return


def _retire_old_profile_orders(inst, st, state, now):
    """Retire unverified resting entries while keeping fills and unresolved reservations."""
    complete = True
    for side, orders in list(st["orders"].items()):
        for order in list(orders):
            if order.get("entry_profile") == "range_net_rr" and order.get("structure_id"):
                continue
            if not order.get("retiring_structure"):
                order["retiring_structure"] = True
                if not _save_range(state):
                    order.pop("retiring_structure")
                    return False
            if not _drop_range_order(inst, st, side, order, "切换净赔率区间模式，撤回旧入场单", now):
                complete = False
    return complete


def register_range_setups(results, now=None):
    """把区间引擎的结论落成挂单（每轮；股票只在正股不交易时段、离正股开始交易 1 小时以上）。先对账再决定：
    不再是可做的区间 → 撤掉没成交的单（已成交的仓位有止损止盈，照常走）；每个市场最多 RANGE_MAX_SYMBOLS 个标的；
    有不是区间系统的仓或单（比如手动单）的标的不碰；RANGE_COOLDOWN_HOURS 小时内有亏损平仓的标的先停。
    每个标的单独兜底、处理完就存状态：一个标的出错不影响别的，也不丢已挂的单。"""
    now = time.time() if now is None else now
    state = _load_range()
    eligible = {s["symbol"] for s in _active(POOL)}
    if isinstance(state, _DegradedRangeState):
        return state  # manage_range_orders still reconciles known orders, cancels and flattens on schedule
    rows = [r for r in (results or []) if r.get("symbol") in eligible]

    def best_e(r):
        return max((float((q or {}).get("expectancy_r") or -9)
                    for side_plans in (r.get("plans") or {}).values() for q in (side_plans or [])),
                   default=-9.0)
    rows.sort(key=lambda r: (POOL_BY_SYMBOL[r["symbol"]]["inst"] not in state, -best_e(r)))
    for res in rows:
        sym = POOL_BY_SYMBOL[res["symbol"]]
        inst = sym["inst"]
        st = state.setdefault(inst, {"symbol": sym["symbol"], "inst": inst})
        st.setdefault("orders", {})
        st.setdefault("filled", {})
        plans = res.get("plans") or {}   # r3.14：两头都在 plans 里（强推 / 放量冲边过滤掉的那一边除外）
        try:
            if brooks_rules.range_net_rr_profile_enabled():
                if not _retire_old_profile_orders(inst, st, state, now):
                    _save_range(state)
                    continue
                rng = res.get("range") or {}
                if rng.get("mode") != "structure" or rng.get("status") != "confirmed" or not rng.get("structure_id"):
                    plans = {}
                else:
                    plans = {side: [p for p in levels if p.get("entry_profile") == "range_net_rr"
                                    and brooks_rules.range_plan_meets_net_rr(side, p)[0]] for side, levels in plans.items()}
                    plans = {side: levels for side, levels in plans.items() if levels}
            if st["filled"]:
                _maybe_release_runner(inst, st, res)   # r3.6：区间转趋势
            if inst in MANUAL_BUSY:   # r3.1：用户在手动操作这个标的，系统不做（挂着的区间单撤掉，已成交的照常管）
                if st["orders"] and _sync_range(inst, st, now) is not None:
                    _drop_side_orders(inst, st, "用户在手动操作这个标的", now)
            elif res.get("outcome") != "trade" or not plans:
                if st["orders"] and _sync_range(inst, st, now) is not None:
                    _drop_side_orders(inst, st, f"不再是可做的区间：{str(res.get('reason'))[:60]}", now)
            elif not (st["orders"] or st["filled"]) and _correlated_busy(sym["symbol"], _system_active_insts(
                    _range_market(inst)) - {inst}):
                log(f"[{inst}] [区间] 同一相关组的 {_correlated_busy(sym['symbol'], _system_active_insts(_range_market(inst)) - {inst})}"
                    " 已经在做（同一相关组同时只做一个），本轮不加")
            elif not (st["orders"] or st["filled"]) and (sum(
                    1 for k, v in state.items() if k != inst and _range_market(k) == _range_market(inst)
                    and (v.get("orders") or v.get("filled"))) >= RANGE_MAX_SYMBOLS or _market_full(inst)):
                log(f"[{inst}] [区间] 已有 {RANGE_MAX_SYMBOLS} 个{'股票' if _range_market(inst) == 'stocks' else '币'}"
                    f"在做（顺势 + 区间合计上限），本轮不加")
            else:
                synced = _sync_range(inst, st, now)
                if synced is not None:
                    held, orders = synced
                    reason, hard = _range_foreign(inst, st, held, orders)
                    if reason:
                        log(f"[{inst}] [区间] {reason}，" + ("不做区间" if hard else "本轮先不动"))
                        if hard:
                            _drop_side_orders(inst, st, "标的上有不是区间系统的仓或单", now)
                    else:
                        losses = trade_guard.recent_losing_closes(inst, hours=RANGE_COOLDOWN_HOURS)
                        if losses is None:
                            log(f"[{inst}] [区间] 查平仓记录失败，本轮不挂新单")
                        elif losses >= 1:
                            log(f"[{inst}] [区间] {RANGE_COOLDOWN_HOURS} 小时内有 {losses} 笔亏损平仓"
                                "（多半是真突破打了止损），先停")
                            _drop_side_orders(inst, st, "刚有亏损平仓，先停", now)
                        else:
                            # r3.25：本轮要新挂的各档大概要多少保证金，不够就撤别的标的上更低期望的旧区间单腾额度（撤旧换新）
                            want_margin = 0.0
                            for s in ("long", "short"):
                                if s in st["filled"]:
                                    continue
                                for plan in (plans.get(s) or []):
                                    tier = plan.get("range_tier")
                                    if any(x.get("tier") == tier for x in (st["orders"].get(s) or [])):
                                        continue   # 这一档已原样挂着，不另占额度
                                    base = sym["long_margin"] if s == "long" else sym["short_margin"]
                                    w = 1.0 if tier == "inner" else RANGE_EDGE_TIER_WEIGHT
                                    want_margin += base * RANGE_MARGIN_FACTOR * w
                            if want_margin > 0:
                                _preempt_quota_for(inst, want_margin, best_e(res), state, now)
                            _place_range_sides(sym, st, plans, res.get("range"), state, now)
                            st["range"] = res.get("range")
            st["refreshed"] = round(now, 1)   # 这个标的本轮处理完（中途出错不记，30 分钟后撤它的挂单）
            _withdraw_if_flagged(inst, st, now)
        except Exception as e:
            log(f"[{inst}] [区间] 登记异常：{e}")
        if not (st["orders"] or st["filled"]):
            state.pop(inst, None)
        _save_range(state)
    return state


def _tp1_done(inst, side):
    """这个方向的系统仓 TP1 是不是已经成交过（防护记的 breakeven / tp_done）；读不到按否。"""
    try:
        rec = (trade_guard.load_state().get("positions") or {}).get(f"{inst}|{side}") or {}
        return bool(rec.get("breakeven")) or int(rec.get("tp_done") or 0) >= 1
    except Exception:
        return False


def manage_range_orders(now=None):
    """每轮管理区间系统（熔断检查之前跑，熔断了也要收尾）：对账（认领成交、清掉不在了的单、仓位换过不再认领）、
    反手收尾（两个方向都是区间系统开的 → 平掉先开的）、股票离正股开始交易不到 1 小时撤掉没成交的单、
    不到 15 分钟平掉区间仓（币 24 小时都做，不收尾）。每个标的单独兜底、处理完就存状态。"""
    now = time.time() if now is None else now
    now_utc = datetime.fromtimestamp(now, timezone.utc)
    state = _load_range()
    if not state:
        return
    stock_flatten = range_flatten_due(now_utc) or not RANGE_ENABLED
    stock_stop_new = stock_flatten or not range_entries_allowed(now_utc)
    for inst, st in list(state.items()):
        if _range_market(inst) == "stocks":
            flatten, stop_new = stock_flatten, stock_stop_new
            why_stop = "正股快开始交易，不再挂区间单" if RANGE_ENABLED else "股票区间系统已关闭"
        else:   # r3.1：币 24 小时都做，不收尾；关掉币区间系统时才撤单平仓
            flatten = stop_new = not RANGE_CRYPTO_ENABLED
            why_stop = "币区间系统已关闭"
        if SIGNAL_SOURCE != "rules":   # 信号来源关掉（紧急停）：区间系统也不挂新单、撤掉没成交的（r3.1 审查修正）
            stop_new, why_stop = True, "信号来源已关闭，不再挂区间单"
        entry_block = _entry_block_reason(inst, range_entry=True)
        if entry_block:
            stop_new, why_stop = True, entry_block
            for side_orders in st.get("orders", {}).values():
                for order in side_orders:
                    order["retiring_entry"] = True   # 对账只接受这张入场单的终态回执
        try:
            if brooks_rules.range_net_rr_profile_enabled():
                _retire_old_profile_orders(inst, st, state, now)
            synced = _sync_range(inst, st, now)
            if synced is not None:
                held, _ = synced
                if len(st["filled"]) == 2 and "long" in held and "short" in held:
                    # r3.15：先开的那腿以本地认领时戳 at 为准（_claim 时写、单调稳定）；交易所 cTime 在部分成交 /
                    # 加仓 / 重连时会被刷新，拿它判定可能把刚成交的反手腿误当“先开的”平掉、留下逆势裸奔仓。
                    at_l, at_s = st["filled"]["long"].get("at"), st["filled"]["short"].get("at")
                    if at_l and at_s:
                        old = "long" if at_l <= at_s else "short"
                        cl, cs = held["long"].get("cTime"), held["short"].get("cTime")
                        if cl and cs and ("long" if cl <= cs else "short") != old:
                            log(f"[{inst}] [区间] 反手：本地认领时戳与交易所 cTime 判定的先开腿不一致，按认领时戳平{_SIDE_CN[old]}单")
                    else:   # 认领时戳缺失（旧状态升级）才退回交易所 cTime
                        cl, cs = held["long"].get("cTime"), held["short"].get("cTime")
                        old = "long" if (cl or 0) <= (cs or 0) else "short"
                    new = "short" if old == "long" else "long"
                    log(f"[{inst}] [区间] 反手：{_SIDE_CN[new]}单已成交，平掉先开的{_SIDE_CN[old]}单（{held[old]['pos']} 张）")
                    if trade_guard.close_position_market(inst, old, log):
                        st["filled"].pop(old, None)
                for side in [x for x in list(st["orders"]) if x in st["filled"] and _tp1_done(inst, x)]:
                    # r3.2 审查修正：部分成交后 TP1 已成交（止损已移到保本）：剩下没成交的入场单撤掉，免得新成交的那部分
                    # 止损就在自己的入场价上、马上被扫掉。r3.23：该边还挂着的各档都撤（含没成交的边缘档）。
                    _drop_side_orders(inst, st, "TP1 已成交，剩下没成交的入场单不再挂", now, sides=[side])
                if stop_new:
                    _drop_side_orders(inst, st, why_stop, now)
                last = st.get("refreshed") or max([float(o.get("placed") or 0)
                                                   for lst in st["orders"].values() for o in lst] or [0])
                if st["orders"] and last and now - float(last) > RANGE_REFRESH_TIMEOUT_MIN * 60:
                    _drop_side_orders(inst, st, f"区间引擎 {RANGE_REFRESH_TIMEOUT_MIN} 分钟没更新这个标的", now)
                if flatten:
                    for side in list(st["filled"]):
                        if side in held:
                            log(f"[{inst}] [区间] 收尾平仓：{_SIDE_CN[side]}仓 {held[side]['pos']} 张"
                                "（正股快开始交易，区间仓不留）")
                            if not trade_guard.close_position_market(inst, side, log):
                                continue
                        st["filled"].pop(side, None)
                _withdraw_if_flagged(inst, st, now)
            elif entry_block and st.get("orders"):
                _drop_side_orders(inst, st, why_stop, now)
        except Exception as e:
            log(f"[{inst}] [区间] 管理异常：{e}")
        if not st.get("orders") and not st.get("filled"):
            state.pop(inst, None)
        _save_range(state)


def cancel_resting_entries(why):
    """熔断触发时撤掉还没成交的入场单（r3.0）：区间挂单和 r2.9 的条件触发单——熔断是“今天不再开新仓”，
    挂在交易所的单成交就是开新仓。已有仓位的止损止盈不动。撤不掉的下一轮再撤；撤之前部分成交的按成交认领。"""
    state = _load_range()
    for inst, st in list(state.items()):
        st.setdefault("orders", {})
        st.setdefault("filled", {})
        try:
            _drop_side_orders(inst, st, why, time.time())
            _withdraw_if_flagged(inst, st, time.time())
        except Exception as e:
            log(f"[{inst}] [区间] 熔断撤单异常：{e}")
        if not (st["orders"] or st["filled"]):
            state.pop(inst, None)
        _save_range(state)
    pend = _load_pending()
    if any(_has_trigger(v) for v in pend.values()):
        for inst in [k for k, v in pend.items() if _has_trigger(v)]:
            _drop_pending(pend, inst, why)
        _save_pending(pend)


def mark_trigger_fills():
    """防护之前核对真实子单成交（熔断了也做）；本阶段不删除待触发记录。"""
    pending = _load_pending()
    changed = False
    for inst, st in list(pending.items()):
        if st.get("market_client_id"):
            if _reconcile_rule_market(inst, st):
                pending.pop(inst, None)
            changed = True
            continue
        if st.get("trigger_client_id") and not st.get("algo_id"):
            result = _recover_trigger_submission(inst, st)
            if result in ("rejected", "discarded"):
                pending.pop(inst)
            changed = changed or result != "unknown"
            if result != "accepted":
                continue
        if not st.get("algo_id"):
            continue
        ids = _pending_trigger_ids(inst)
        if ids is None or str(st["algo_id"]) not in ids:
            prior = st.get("trigger_claim")
            _reconcile_trigger(inst, st)
            changed = changed or prior != st.get("trigger_claim")
    if changed:
        _save_pending(pending)


def run_pa_parallel(syms, max_parallel=None, timeout=None):
    """并行跑 PA（2026-11-29 r2.2）：每批最多 max_parallel 个子进程，单批超时 timeout 秒。
    返回 {symbol: 带 returncode/stdout/stderr 的结果}，与 run() 的返回值用法相同。"""
    max_parallel = max_parallel or MAX_PARALLEL_PA
    timeout = timeout or PA_TIMEOUT_SEC
    results = {}
    for i in range(0, len(syms), max_parallel):
        procs = []
        for s in syms[i:i + max_parallel]:
            try:
                p = subprocess.Popen(pa_command(s, timeframe_for(s)), stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, cwd=str(BASE))
            except Exception as e:
                results[s["symbol"]] = SimpleNamespace(returncode=-1, stdout="", stderr=f"启动 PA 失败：{e}")
                continue
            procs.append((s, p))
        deadline = time.time() + timeout
        for s, p in procs:
            try:
                out, err = p.communicate(timeout=max(1.0, deadline - time.time()))
                rc = p.returncode
            except subprocess.TimeoutExpired:
                p.kill()
                out, err = p.communicate()
                rc = -9
                err = (err or "") + f"\nPA 超时（>{timeout} 秒），已终止"
            results[s["symbol"]] = SimpleNamespace(returncode=rc, stdout=out or "", stderr=err or "")
    return results


def trade_one(sym, timeframe, pa=None) -> None:
    """单个标的的一轮：PA 分析 -> Tier 1 / Tier 2a / Tier 2b -> 护栏 -> 执行。
    timeframe 由调用方传（2026-11-29 r2.2 起股票和币都是 15m）。
    pa：并行跑好的 PA 结果（run_pa_parallel 的返回值之一）；为 None 时在这里单独跑 PA。"""
    inst = sym["inst"]
    if brooks_rules.range_net_rr_profile_enabled():
        return
    out_dir = f"headless_out_{sym['symbol'].lower()}_live"
    dec_path = BASE / out_dir / "decision_summary.json"
    r = pa if pa is not None else run(pa_command(sym, timeframe))
    if r.returncode != 0:
        log(f"[{inst}] PA 分析失败 rc={r.returncode}，跳过。尾部：{(r.stdout + r.stderr)[-300:]}")
        return
    try:
        d = json.loads(dec_path.read_text(encoding="utf-8"))
    except Exception as e:
        log(f"[{inst}] 读决策文件失败 {e}，跳过。")
        return
    dec = d.get("stage2_decision") or {}
    term = (d.get("stage2_terminal") or {}).get("outcome")
    conf = dec.get("trade_confidence") or 0
    log(f"[{inst}] PA 决策：outcome={term} 方向={dec.get('order_direction')} "
        f"类型={dec.get('order_type')} 信心={conf} 入场={dec.get('entry_price')}")
    half_long = sym["long_margin"] * TIER2_MARGIN_FACTOR
    half_short = sym["short_margin"] * TIER2_MARGIN_FACTOR
    # Tier 1：完整计划 + 信心 >= MIN_CONFIDENCE，全仓，限价单等回踩
    if term == "trade" and plan_risk_ok(dec, inst) and bridge_check(
            dec_path, inst, sym, MIN_CONFIDENCE,
            sym["long_margin"], sym["short_margin"]):
        # 平仓设计 2（用户 2026-11-28 11:23 三项全做）：反向 Tier 1 信号先平旧仓再开新仓，
        # 不再两边同时拿对冲仓。只 Tier 1 触发（Tier 2a/2b 信心不足，不动旧仓）。
        is_long = dec.get("order_direction") in ("做多", "long")
        opp = "short" if is_long else "long"
        side = "long" if is_long else "short"
        # 趋势确认过滤（用户 2026-11-28 20:10 批准）：逆势不做。否决在反向平仓之前——
        # 被否掉的信号不值得平掉一个顺趋势的旧仓。
        trend, dist = trend_state(inst)
        ok_t, why_t = trend_allows(trend, dist, is_long)
        if not ok_t:
            log(f"[{inst}] Tier 1 趋势确认否决：{why_t}，不开新仓（也不平反向旧仓）。")
            return
        cur = positions(inst)
        if cur is None:
            log(f"[{inst}] Tier 1：查仓位失败，反向平仓前无法确认旧仓，本轮跳过。")
            return
        has_opp = any(p["posSide"] == opp and p["pos"] > 0 for p in cur)
        has_same = any(p["posSide"] == side and p["pos"] > 0 for p in cur)
        # 2026-11-28 16:10 的“同向已有仓不平对冲腿”已撤回：独立复查指出，平掉对冲腿
        # 才是 11:23 批准的设计（强反向信号终结双边持仓）；真正的问题是平完后新单被
        # “不加仓”拦住、方向上只剩残仓。改为：照常平掉对冲腿，并允许新单补仓
        # （allow_same_dir_residual，额度检查仍按残仓保证金 + 新单算）。
        closed_opp = False
        if has_opp:
            log(f"[{inst}] 反向信号平仓：现有 {opp} 仓，先市价平掉再开 {dec.get('order_direction')}。")
            if not trade_guard.close_position_market(inst, opp, log):
                log(f"[{inst}] 旧仓平不掉，本轮不开新仓。")
                return
            closed_opp = True
        guards_and_execute(sym, dec, dec_path, sym["long_margin"], sym["short_margin"], "Tier 1",
                           allow_same_dir_residual=closed_opp)
        return
    # 读最新 record：预期方向 + 主方向 + 支撑阻力（Tier 2 用）
    rec = load_latest_record(sym)
    stage1, s2dec = rec if rec else ({}, {})
    ncp = (s2dec or {}).get("next_cycle_prediction") or {}
    log(f"[{inst}] 预期：下一周期 {ncp.get('direction') or '未知'} / {ncp.get('cycle') or '未知'}，"
        f"主方向 {_primary_direction(stage1) or '未知'}。")
    if term == "trade":
        # Tier 2a：有完整计划且 TIER2_MIN_CONFIDENCE <= 信心 < MIN_CONFIDENCE，预期不反向 -> 半仓
        if TIER2_MIN_CONFIDENCE <= conf < MIN_CONFIDENCE:
            is_long_plan = dec.get("order_direction") in ("做多", "long")
            ok, why = expectation_agrees(stage1, s2dec, is_long_plan)
            if ok:
                # 下根 K 线否决只拦市价对冲单（用户 2026-11-28 21:08）：
                # 限价单豁免——等的就是回踩，下一根逆着走正是成交机制。
                ok_b, why_b = (True, "限价单豁免")
                if _is_hedge_order(inst, is_long_plan):
                    ok_b, why_b = next_bar_agrees(dec.get("next_bar_prediction"), is_long_plan)
                if not ok_b:
                    log(f"[{inst}] Tier 2a 下根 K 线否决（市价对冲单）：{why_b}，不下单。")
                else:
                    trend, dist = trend_state(inst)
                    ok_t, why_t = trend_allows(trend, dist, is_long_plan)
                    if not ok_t:
                        log(f"[{inst}] Tier 2a 趋势确认否决：{why_t}，不下单。")
                    elif plan_risk_ok(dec, inst) and bridge_check(
                            dec_path, inst, sym, TIER2_MIN_CONFIDENCE, half_long, half_short):
                        guards_and_execute(sym, dec, dec_path, half_long, half_short, "Tier 2a")
                    else:
                        log(f"[{inst}] Tier 2a 桥接校验未通过，不下单。")
            else:
                log(f"[{inst}] Tier 2a 不满足：{why}。")
        else:
            log(f"[{inst}] 计划信心 {conf} 不在 Tier 2a 区间 "
                f"[{TIER2_MIN_CONFIDENCE}, {MIN_CONFIDENCE})，不下单。")
        return
    # Tier 2b：无计划，按预期 + 支撑阻力构造限价单，半仓
    # 2026-11-29 审查：只在模型本轮没找到方案（outcome=wait）时合成。outcome=reject 表示
    # 模型有方案但被 10.3 交易者方程、§14 硬性禁止或程序校验否掉了，程序不能在同一轮
    # 另造一单绕过这些否决（原逻辑对 reject 也会走 Tier 2b）。
    if term != "wait":
        log(f"[{inst}] Tier 2b 跳过：本轮 outcome={term}（方案已被方程/§14/校验否决），不合成预期单。")
        return
    live_px = trade_guard.live_price(inst)
    plan, why = build_tier2b_plan(sym, stage1, s2dec, live_px)
    if plan is None:
        log(f"[{inst}] Tier 2b 不满足：{why}。")
        return
    if TIER2B_MODE != "live":
        _record_tier2b_shadow(sym, plan, why, live_px)
        return
    synth_path = BASE / out_dir / "decision_tier2b.json"
    synth_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    log(f"[{inst}] Tier 2b 构造：{why}。")
    is_long_2b = plan["stage2_decision"].get("order_direction") in ("做多", "long")
    trend, dist = trend_state(inst)
    ok_t, why_t = trend_allows(trend, dist, is_long_2b)
    if not ok_t:
        log(f"[{inst}] Tier 2b 趋势确认否决：{why_t}，不下单。")
        # 否决的计划文件不能留着，防护会把它当有效计划用（同 M3）。
        try:
            synth_path.unlink(missing_ok=True)
        except Exception:
            pass
        return
    # 下根 K 线否决只拦市价对冲单（用户 2026-11-28 21:08）：限价单豁免。
    ok_b, why_b = (True, "限价单豁免")
    if _is_hedge_order(inst, is_long_2b):
        ok_b, why_b = next_bar_agrees(s2dec.get("next_bar_prediction"), is_long_2b)
    if not ok_b:
        log(f"[{inst}] Tier 2b 下根 K 线否决（市价对冲单）：{why_b}，不下单。")
        try:
            synth_path.unlink(missing_ok=True)
        except Exception:
            pass
        return
    if bridge_check(synth_path, inst, sym, TIER2_MIN_CONFIDENCE, half_long, half_short):
        guards_and_execute(sym, plan["stage2_decision"], synth_path,
                           half_long, half_short, "Tier 2b")
    else:
        log(f"[{inst}] Tier 2b 桥接校验未通过，不下单。")
        # 2026-11-28 复查 M3：校验没通过的计划文件不能留着，防护会把它当有效计划用。
        try:
            synth_path.unlink(missing_ok=True)
        except Exception:
            pass


def is_weekend_beijing():
    """北京时间周六/周日。进程时区在 exec（CST）与 cron（UTC）下不一致，直接按 UTC+8 算。"""
    return time.gmtime(time.time() + 8 * 3600).tm_wday >= 5


def main():
    cycle_started_at = datetime.now(timezone.utc)
    log(f"=== 周期开始 === 配置版本 {CONFIG_VERSION}")
    # 2026-11-28 复查 M2：周期互斥锁。单轮耗时超过 15 分钟时（PA 超时 300 秒 × 2、
    # CLI 重装 180 秒），下一轮会重叠启动，并发下单、互相覆盖 state。
    # flock 抢不到直接退出；进程退出/崩溃时锁自动释放，不会卡住下一轮。
    try:
        import fcntl
        _lock_f = open(BASE / "auto_trade.lock", "w")
        # r3.6 审查修正：每分钟的手动仓检查（ops/manual_guard.py）会短暂占锁——等它放锁，最多 90 秒，不整轮跳过
        for _try in range(46):
            try:
                fcntl.flock(_lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if _try == 45:
                    raise
                time.sleep(2)
    except Exception:
        log("=== 周期结束（上一轮还在跑，跳过本轮）===")
        return 0
    if not ensure_okx_cli():
        log("=== 周期结束（okx CLI 缺失且重装失败，跳过本轮）===")
        return 0
    try:   # r3.8：候选池（每 UNIVERSE_REFRESH_HOURS 小时按交易所的合约信息和成交额重挑一次）
        refresh_universe()
    except Exception as e:
        log(f"[候选池] 刷新异常：{e}（沿用上次的）")
    inst_ids = [s["inst"] for s in POOL]  # 熔断按全部池内标的算已实现盈亏，不只入选的 4 个
    try:   # r3.13：动态总额度（按累计已实现系统净盈亏调整，盈加亏减、地板 250、封顶 1000；每单 4% / 每日上限按比例走）
        refresh_quota(inst_ids)
    except Exception as e:
        log(f"[额度] 刷新异常：{e}（沿用上次额度 {total_margin():g}）")
    # 0a. 交易模式（2026-11-29 r2.2，方案 A）：币全天做，股票只在美股时段做，两者可同时生效。
    modes = active_modes()
    log(f"[模式] {'+'.join(modes) if modes else 'off'}"
        "（stocks=美股时段做股票，crypto=币，off=只防护）")
    selected = []
    for m in modes:
        for s in get_selection(m):
            if s not in selected:
                selected.append(s)
    if not modes:
        selected = get_selection("stocks")  # 只为防护：沿用当日选标，落选标的的防护在下面另外补
    # 0. 防护检查：入选的 4 个 + 落选但有持仓/挂单的池内标的
    #    （落选标的的挂单成交了要补保护单、过期了要撤，不能扔下不管）
    live = live_pool_insts()
    guard_syms = list(selected)
    for s in POOL:
        if s["inst"] in live and s not in guard_syms:
            guard_syms.append(s)
            log(f"[{s['inst']}] 今日未入选但有持仓/挂单，防护照常管。")
    # r3.1 审查修正：防护之前先把 r2.9 触发单的成交记成系统仓（触发后的单不一定带 tag，防护按归属决定管不管）
    try:
        _retire_ineligible_pending()
    except Exception as e:
        log(f"[规则] 撤退役入场计划异常：{e}")
    try:
        mark_trigger_fills()
    except Exception as e:
        log(f"[规则] 认领触发单成交异常：{e}")
    # 区间系统（r3.0）也在防护之前：认领成交、判断混合仓、反手收尾、正股快开始交易时撤单平仓（熔断了也要收尾）。
    # r3.1 复审修正：原来在防护之后，并进了手动单的仓会先被防护当成系统仓改止损、挂止盈，再被标成混合仓
    try:
        manage_range_orders()
    except Exception as e:
        log(f"[区间] 管理异常：{e}")
    for s in guard_syms:
        try:
            trade_guard.cancel_stale_orders(s["inst"], log, keep_ids=range_order_ids(s["inst"]))
        except Exception as e:
            log(f"[{s['inst']}] 清挂单检查异常：{e}")
        try:
            trade_guard.reconcile_algos(s["inst"], log, s["lot_sz"])
        except Exception as e:
            log(f"[{s['inst']}] 保护单对账异常：{e}")
        try:
            trade_guard.protect_profits(s["inst"], log, s["tick_sz"])   # r3.2：TP1 后保本、TP2 后止损移到 TP1
        except Exception as e:
            log(f"[{s['inst']}] 止盈后移止损异常：{e}")
        try:
            trade_guard.close_stale_positions(s["inst"], log)
        except Exception as e:
            log(f"[{s['inst']}] 时间止损异常：{e}")
        try:
            trade_guard.attach_missing_oco(
                s["inst"], s["lot_sz"], log,
                BASE / f"headless_out_{s['symbol'].lower()}_live" / "decision_summary.json",
                s["tick_sz"])
        except Exception as e:
            log(f"[{s['inst']}] 裸仓检查异常：{e}")
        try:   # r3.3：用户的手动仓完全没有止损时，挂一张只防爆仓的兜底止损（用户自己的单一张不碰）
            trade_guard.protect_manual_positions(s["inst"], log, s["tick_sz"])
        except Exception as e:
            log(f"[{s['inst']}] 手动仓兜底止损异常：{e}")
    # 0a'. 股票不过夜（r2.7）：收盘前 15 分钟到收盘后 30 分钟，平掉当天开的股票仓（熔断检查之前做，熔断了也要平）
    try:
        flat_stocks_before_close()
    except Exception as e:
        log(f"收盘前平仓检查异常：{e}")
    try:   # r3.2：休市时段的股票顺势单到时撤掉、休市时段开的仓正股开始交易前平掉（熔断了也要做）
        cancel_due_closed_triggers()
        flatten_closed_stock_trend()
    except Exception as e:
        log(f"休市时段股票顺势仓收尾异常：{e}")
    # 0b. 每日熔断：触发后今天不再开新仓
    status = None
    try:
        status = trade_guard.breaker_status(inst_ids, log)
        if status == "tripped":   # r3.1 审查修正：真的亏到熔断线才撤挂着的入场单
            try:
                cancel_resting_entries("熔断：今天不再开新仓")
            except Exception as e:
                log(f"熔断后撤入场单异常：{e}")
            log("=== 周期结束（熔断，今天不再开新仓）===")
            return 0
        if status != "ok":   # 查不到平仓记录：本轮不开新仓，挂着的单不撤（一次查询失败不该撤光）
            log("=== 周期结束（熔断检查查不到记录，本轮不开新仓）===")
            return 0
    except Exception as e:
        log(f"熔断检查异常：{e}（保守处理：本轮不开新仓）")
        log("=== 周期结束（熔断检查失败，跳过开仓）===")
        return 0
    finally:
        if status != "ok":
            _observe_stock_ranges_if_due(cycle_started_at)
    # 0b''. 规则策略（r2.6）：每轮先检查待触发的突破单；PA 轮次跑规则引擎、登记新形态，再检查一次。
    # r3.1：用户在手动操作的标的（两套系统都跳过、撤掉系统挂着的入场单）
    global MANUAL_BUSY
    SYSTEM_POS_INSTS.clear()
    try:
        MANUAL_BUSY = manual_busy_insts()
    except Exception as e:
        log(f"[手动] 判断用户手动操作异常：{e}")
    range_only = brooks_rules.range_net_rr_profile_enabled()
    macro_3r = brooks_rules.macro_trend_3r_profile_enabled()
    if SIGNAL_SOURCE == "rules":
        try:
            process_rule_triggers()
        except Exception as e:   # r3.2 审查修正：一个出错不让整轮的规则 / 区间都停
            log(f"[规则] 检查待触发单异常：{e}")
        pa_round = datetime.now(timezone.utc).minute % 15 < 5
        if not range_only and modes and pa_round:
            register_rule_setups(run_rules_shadow(selected, modes))
            process_rule_triggers()
        # r3.2：正股休市时段，股票合约照币的做法跑 1H / 15m 顺势（交易时段的股票系统这时不跑；离正股开始交易 1 小时起
        # 不开新仓、15 分钟前平掉）。同一标的和区间系统互斥，先占住的那套做
        if not range_only and not macro_3r and STOCK_CLOSED_TREND_ENABLED and pa_round and range_entries_allowed():
            try:
                register_rule_setups(run_closed_stock_trend())
                process_rule_triggers()
            except Exception as e:
                log(f"[规则] 休市时段股票顺势异常：{e}")
        # r3.0：股票区间系统（正股不交易的时段；离正股开始交易不到 1 小时就不挂新单）。每轮（5 分钟）都按最新 K 线
        # 重算区间、调整挂单（用户 2026-11-30：挂单价要动态调整），记录只在 PA 轮次写，免得记录文件太大
        if not macro_3r and RANGE_ENABLED and range_entries_allowed():
            try:
                register_range_setups(run_range_rules("stocks", record=pa_round))
            except Exception as e:
                log(f"[区间] 登记异常：{e}")
        elif not macro_3r:
            _observe_stock_ranges_if_due(cycle_started_at)
        # r3.1：币区间系统，24 小时每轮都跑
        if not macro_3r and RANGE_CRYPTO_ENABLED:
            try:
                register_range_setups(run_range_rules("crypto", record=pa_round))
            except Exception as e:
                log(f"[区间] 币区间登记异常：{e}")
        if range_only:
            log("=== 周期结束（净赔率区间：已核对遗留入场，仅登记区间计划）===")
        else:
            log("=== 周期结束（规则策略：本轮已检查待触发突破单）===")
        return 0
    # 0b'. 信号来源关闭（r2.5）：不调用 LLM、不开新仓。上面的防护和熔断检查已经照常跑完。
    if SIGNAL_SOURCE == "off":
        # r2.6：防护做完后，PA 轮次（每个 15 分钟块的前 5 分钟）跑规则引擎影子分析，只记录不下单
        if not range_only and RULES_SHADOW and modes and datetime.now(timezone.utc).minute % 15 < 5:
            run_rules_shadow(selected, modes)
        log("=== 周期结束（信号来源已关闭：LLM 停用、规则策略开发中，本轮只做防护，不开新仓）===")
        return 0
    # 0c. 不在任何交易模式里（只有 CRYPTO_ALL_DAY=False 且美股休市时才会出现）：只防护，不花 token。
    if range_only:
        log("=== 周期结束（净赔率区间模式已停用旧信号源入场）===")
        return 0
    if not modes:
        log("=== 周期结束（不在交易时段，本轮只做防护，不开新仓）===")
        return 0
    # 1. 跑 PA + 执行（2026-11-29 r2.2）：股票和币都是 15m。调度每 5 分钟跑一轮，
    #    PA 只在每个 15 分钟块的前 5 分钟内跑一次（minute % 15 < 5，不依赖调度对齐到整 15 分），
    #    其余轮次只做防护。先预筛（连续亏损暂停、波动太小），再并行跑 PA，最后逐个按 Tier 处理。
    now_min = datetime.now(timezone.utc).minute
    if now_min % 15 >= 5:
        log(f"[模式] 当前分钟 {now_min} 不在 15 分钟块前 5 分钟内，本轮只做防护，不跑 PA（15m 周期）。")
        log("=== 周期结束（PA 每 15 分钟跑一次，本轮只做防护）===")
        return 0
    if CRYPTO_ROTATE and "crypto" in modes:
        # r2.4：股票按当日选标；币从币池按 15m 波动轮换（不用固定的 BTC/ETH/SOL）
        todo = symbols_for_pa([s for s in selected if s in POOL_STOCKS]) + rotate_crypto()
    else:
        todo = symbols_for_pa(selected)
    log(f"[PA] 本轮分析 {len(todo)} 个标的：{[s['symbol'] for s in todo]}（并行，每批最多 {MAX_PARALLEL_PA} 个）")
    results = run_pa_parallel(todo)
    for s in todo:
        try:
            trade_one(s, timeframe_for(s), pa=results.get(s["symbol"]))
        except Exception as e:
            log(f"[{s['inst']}] 本轮异常：{e}")
    log("=== 周期结束 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
