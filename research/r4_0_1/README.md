# 核心池区间净赔率的离线回放

## 从行情重建逐事件账户

在带 r4.0.1 工程补丁的仓库根目录执行。入口从同一批公开 5 分钟行情重建决策与尾仓调整条件，依据报价变化逐次决定挂单、重挂和撤单，按实际合约步长模拟资金预留与分段退出。

```shell
python research/r4_0_1/profit_review/profile_portfolio/run_profile.py --repo . --out ../range-event-output
python research/r4_0_1/profit_review/profile_portfolio/verify_dynamic.py ../range-event-output
```

订单、逐腿成交及汇总分别写入 order_events.json、exit_legs.json 和 summary.json。输入行情已随包提供，运行过程中会重新生成所有计划。在 Windows 需要离线时区库时，可传入 `--tz-wheel-dir`。合约表只含 16 个标的的面值、手数步长、最小手数和跳价。[公开规格来源](https://github.com/tx1ang0303-cloud/PA_MUSE_DATA/blob/bfe67fe28a56dbec7508831575d959672e0cf5a1/2026-12-02_001608/state/instruments_meta.json)

固定 10 倍杠杆与 500 USDT 的分段保护模型在原费、额外 2bp、额外 5bp 情形分别平仓 10、4、3 笔，净盈亏分别为 +14.5207、+4.9257、−3.4796 USDT。最后增加的成本情形已经亏损。三种成本各自重新生成报价，成交样本很小。[逐事件方法及局限](profit_review/profile_portfolio/PROFILE_METHOD.md)

不同版本的 Python 或 zlib 可能把相同决策文本压为不同字节。此固定数据样本的 desired.jsonl.gz 解压后应有 649 行，原始 UTF-8 字节的 SHA-256 为 `92369b63f97fcc990025ed2a8bd22cea3d371916fd1109ab611974e1df041093`。

## 整档 TP1 的简化对照

从 16 个核心合约的已收 5 分钟 OHLCV 重建区间，当某档位到第一止盈价的扣费后收益至少等于到止损价的扣费后亏损时，模拟提交该档限价单。程序逐根推进，登记后的下一根起可以成交。以 500 USDT 空账户开始，模拟成交占用额度，结算时逐笔计毛、净盈亏及回撤。本研究目录可随 r4.0.1 工程修复安装，入口仅运行历史回放。

在已应用 r4.0.1 工程补丁的仓库根目录运行以下命令。使用 Python 3.11 或以上和策略仓现有的 Python 依赖。系统需可读取美国纽约时区数据，Windows 可在同一解释器安装 tzdata 或使用下述本地 wheel 选项。

```shell
python research/r4_0_1/profit_review/run_range_only.py --repo . --out ../range-paper-output
```

输出目录内含从行情得到的 tickets.csv、每种交易成本与杠杆的逐笔成交、summary.json 和记录 16 份输入与跳价文件 SHA-256 的 run_metadata.json。若系统环境需要离线时区库，可额外指定 `--tz-wheel-dir <含tzdata的wheel目录>`。

样本北京时间 2026-11-23 09:35 至 2026-12-02 09:40，较早的行情用于预热。5、10、20 倍固定杠杆属于模拟假设，额外 0、2、5 个基点是整笔往返交易的成本压力。10 倍原费 9 笔，净额 +17.55604 USDT；加 2 个基点 3 笔，净额 +6.13959；加 5 个基点 2 笔，净额 +0.58304。原费后半段仅一笔，加 5 个基点时两笔均在前半段。所有压力组在最后增加的 13 小时 55 分钟内都没有新增成交。完整生产交易还包含顺势和分段退出等逻辑；这项研究只做区间并按整档到 TP1 或止损结算。研究未通过事先确定的成交数与成本压力门槛。

程序使用仓库内的 brooks_rules、range_structure、auto_trade_cycle、pa_headless_run 及 PA_Agent 行情类型。公共行情由历史归档与已收快照按开盘时间去重合并，固定源版本为 bfe67fe28a56dbec7508831575d959672e0cf5a1。研究包仅保留 16 个实际使用的 5 分钟合约文件。[历史归档](https://github.com/tx1ang0303-cloud/PA_MUSE_DATA/tree/bfe67fe28a56dbec7508831575d959672e0cf5a1/history_2026-12-01) · [最新纳入的行情快照](https://github.com/tx1ang0303-cloud/PA_MUSE_DATA/tree/bfe67fe28a56dbec7508831575d959672e0cf5a1/2026-12-02_014108/candles)
