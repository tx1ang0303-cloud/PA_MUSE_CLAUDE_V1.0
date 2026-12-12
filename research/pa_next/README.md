# PA Next · 独立离线研究

**仅供 Muse 审阅和离线运行，交易验收未通过。** 无生产入口、交易适配器、账户配置、定时任务或下单开关。不要把候选记录送入执行器。旧系统保持唯一写入方。此目录可独立复制，运行时不导入历史版本。

## 运行

Python 3.11+。先进入本目录。单元测试和观察器只需要标准库，历史回放还需 NumPy，验证环境为 Python 3.12 和 NumPy 2.3.5。测试会在临时目录创建独立数据库。

```sh
python -B test_system.py -v
python -B observer.py init ../paper-state
python -B observer.py observe ../paper-state
python -B observer.py scan ../paper-state < example.jsonl
python -B observer.py hourly ../paper-state
python -B observer.py rollback ../paper-state
python -B observer.py status ../paper-state
```

示例是合成行情。init 只在新目录首次运行，默认停用。scan 从标准输入逐行读 JSON。每包包括 symbol、market（crypto 或 stock）、tick、now、按时间排序的 48 根 bars，每根含 end、open、high、low、close、confirmed。end 和 now 使用 UTC 整秒，end 是 15 分钟 K 线收盘时间。股票类永续另需 session 及 history，前者是本次常规时段的 [开盘秒, 收盘秒]，后者为足够覆盖窗口的前序常规时段数组。数据源对确认标记、时钟、交易日和报价负责。这里不读取账户或网络。hourly 的 real_fills 为 null，未接成交对账。rollback 停用本观察器并使旧进程令牌作废，保留审计记录。它不操作服务器版本、交易所订单或旧系统状态。相同收盘时刻遇到不同输入会停用，保留首份记录以供复核。

## 交易假设

- structure.py 依据重叠与方向效率区分区间，宽区间只模拟假突破回归中部。趋势要求已确认的高低点同向移动，回调中按越过前棒的不同尝试区分 H1/H2 与 L1/L2。波段位置由已确认摆点定义。主趋势反转只记录阶段。信号棒后只等一根触发。
- safety.py 是只读的仓位归属、保护价、风险容量与回执状态模型。仅在外部已核验完整的手动仓快照上计算固定保护与净浮盈跟踪建议。没有手动止盈或平仓接口。未知状态保留待核风险。切换检查无法授予交易权限。
- replay.py 用结构失效点、既有极值或区间中部计算价格。单边合计成本假定为 7 基点，压力情形取双倍，资金费另计。R 为实际模拟入场至初始止损的价差。触发事件可重叠，不能把总 R 看成账户收益。
- validation.py 使用已结束的前半段样本筛选，再观察后半段。只做诊断，交易授权始终关闭。计划净空间两倍的敏感性分析不改变目标。

## 离线复现

仓库不附原始行情。提供本地 data 目录后执行，目标目录必须尚不存在。

```sh
python -B replay.py ../data study.json ../rerun --jobs 3
python -B validation.py ../rerun study.json
```

study.json 中 begin 含、end 不含，单位秒。data 下的 specs.json 与 stock_specs.json 按 symbol 提供 tickSz。每个 SYMBOL.npz 包含两个不使用 pickle 的数值矩阵。bars 列为开盘毫秒时间戳、开高低收和可选成交额，含预热及盘外连续 15 分钟数据。funding 列为结算毫秒时间戳与带符号费率。只使用已收盘且按时间排序的历史数据，缺失或异常输入需先核查。输出 events.csv、summary.csv、counts.json、screen.csv、sensitivity.csv 和 symbols.csv。

本次研究在指定样本中未通过净收益与成本压力条件。未验证真实成交、深度、清算、动态规格、完整风险预算、券商交易或生产回滚。严禁将本目录作为发布目标。
