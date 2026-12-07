[V6.1.4 入场回放与诊断](V6.1.4.md)

> **[V6.1.3 增量补丁](V6.1.3.md)** 锁定 SOXL 手动仓的保护价与预算，加快八币趋势扫描，并增加 SOXL 趋势观察和离线盲标。请在正式提交上合入并核验。

> **[V6.1.2 候选补丁](V6.1.2.md)** 优化核心币行情读取，补查旧触发单状态，并分别导出趋势下单耗时与 16 个标的的区间观察。合入前请核对生产认仓修复的版本。

> **[V6.1](V6.1.md)** 在正常交易周期中自动为 8 个股票合约与 8 个币种分别记录单侧支撑和压力。5 分钟定价，15 分钟标记方向，15 秒识别反复试探，1 分钟并行对照。观察结果不发送委托。原策略和保护沿用 [V6.0](V6.0.md)。纯趋势信号预览使用 `python run_optimized_demo.py --dry-shadow`。以下为早期接入记录。

# OKX 模拟盘跑通 + PA Agent 接入（Demo，不动真钱）

已验证的部分（2026-11-28 03:20，VM 上）：
- Node v24.22.1 / npm 10.9.4
- `npm install -g @okx_ai/okx-trade-cli` 已装好
- `okx market ticker BTC-USDT` 不用 Key 就能跑，当时 BTC-USDT 59968.3

没做的部分（要你配合）：
- 模拟盘 API Key 还没创建、还没填进配置
- 还没做任何模拟盘下单（连模拟单也没下）

## 1. 先在 OKX 创建模拟盘 Key（你自己在官网/App 里做，别发 Key 给我）

网页版：
1. 登录 OKX
2. Trade（交易）> Demo Trading（模拟盘）
3. Personal Center（个人中心）> Demo Trading API
4. Create Demo Account API key，权限只开 Read + Trade，不要开 Withdraw
5. 自己设一个 Passphrase，创建完立刻复制保存好 API Key 和 Secret Key
   - Secret Key 只显示一次，关了就找不回来，只能删了重建
   - 实盘 Key 在模拟盘里不能用，模拟盘 Key 在实盘里也不能用

## 2. 在要跑的那台电脑上装 CLI

PA Agent 和 OKX CLI 最好装在同一台电脑上，因为桥接脚本要读 PA Agent 的文件。
- PA Agent 主支持 Windows 10/11，macOS 12+ 只能用 TradingView 数据源
- 所以优先选 Windows；Mac 也行，但数据源只能选 TradingView

那台电脑上：
```bash
node --version   # 要 >= 18
npm install -g @okx_ai/okx-trade-mcp @okx_ai/okx-trade-cli
okx market ticker BTC-USDT   # 不用 Key，能出价就说明 CLI 通了
```

## 3. 填配置

把 `config.toml.template` 复制成 `~/.okx/config.toml`，只填 `[profiles.demo]` 那三行：
- api_key / secret_key / passphrase
- `demo = true` 千万别删，删了就是实盘
- `default_profile = "demo"`

检查连接（只查余额，不下单）：
```bash
okx --profile demo account balance
okx --profile demo spot orders
```

## 4. PA Agent 那边怎么接

PA Agent 本身不连 OKX、不下单，它只做决策层：
- 数据源：做 BTC 就选 TradingView（`OKX:BTCUSDT`）或 yfinance（`BTC-USD`）
- 点“提交分析”，等两阶段跑完
- 它会把决策写进 `trade_records/<symbol>_<timeframe>.csv`，关键字段：
  `order_direction / order_type / entry_price / stop_loss_price /`
  `take_profit_price / take_profit_price_2 / trade_confidence / terminal_outcome`
- 只有 `terminal_outcome=trade` 且信心够高才值得执行，wait / reject 直接跳过

桥接脚本 `pa_agent_bridge.py` 就是读这个 CSV 翻译成 OKX 命令：
```bash
# 先 dry-run，只打印，不下单
python3 pa_agent_bridge.py --watch trade_records/BTCUSDT_15m.csv --once

# 确认命令没问题，再加 --execute 跑模拟盘（每单默认 10 USDT 现货）
python3 pa_agent_bridge.py --watch trade_records/BTCUSDT_15m.csv --execute
```

桥接里写死的安全规则：
- 只认 `terminal_outcome=trade`
- `trade_confidence < 70` 跳过
- entry / 止损 / 止盈缺一个就跳过
- 只做现货，不做合约、不开杠杆
- 只认 `--profile demo`，绝不碰 live
- 止盈止损先不自动挂，等主单跑通再另挂 algo 单

## 5. 跑通检查清单

- [ ] `okx market ticker BTC-USDT` 能出价
- [ ] `okx --profile demo account balance` 能出模拟盘余额
- [ ] PA Agent 跑一次 BTC 分析，`trade_records/` 里出现新的一行
- [ ] 桥接 dry-run 打印出的 OKX 命令，方向/价格/金额都对得上
- [ ] 你确认后，才用 `--execute` 下一笔 10 USDT 模拟盘现货单
- [ ] 下完用 `okx --profile demo spot orders` 和 `account balance` 核对成交

## 6. 现在卡住的两件事

1. 在哪台电脑上跑？Windows 还是 Mac？（PA Agent 在 Windows 上最完整）
2. 模拟盘 Key 建好了吗？建好后不要直接发 Key，在你那台电脑上按上面第 3 步填进 `~/.okx/config.toml` 就行，填完告诉我一声，我再帮你测余额那一步。

实盘的事等模拟盘跑通再说，现在配置里不要填 live。
