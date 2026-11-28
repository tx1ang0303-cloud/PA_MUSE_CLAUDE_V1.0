"""趋势确认过滤（2026-11-28 20:10 用户批准；20:17 用户定门槛不要太高，改成只拦强逆势）：
1H 50 周期均线，顺势放行；逆势时现价离均线不到 0.5% 不拦，离得远才拦。
取不到趋势时不确认（保守跳过）。"""
import sys

sys.path.insert(0, "/home/hatch/workspace/okx-demo-setup")
import auto_trade_cycle as cyc

PASS, FAIL = [], []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print(("PASS " if ok else "FAIL ") + name + f" | got={got} want={want}")


# --- trend_allows（新签名：trend, dist, is_long）---
ok, _ = cyc.trend_allows("up", 0.01, True)
check("顺势做多 -> 通过", ok, True)
ok, _ = cyc.trend_allows("down", -0.01, False)
check("顺势做空 -> 通过", ok, True)
ok, _ = cyc.trend_allows("up", 0.01, False)
check("逆势做空且离均线 1% -> 否决", ok, False)
ok, _ = cyc.trend_allows("down", -0.01, True)
check("逆势做多且离均线 1% -> 否决", ok, False)
ok, _ = cyc.trend_allows("up", 0.002, False)
check("逆势做空但离均线仅 0.2% -> 不拦", ok, True)
ok, _ = cyc.trend_allows("down", -0.002, True)
check("逆势做多但离均线仅 0.2% -> 不拦", ok, True)
ok, why = cyc.trend_allows(None, None, True)
check("趋势取不到 -> 否决（保守）", ok, False)
print("  否决原因:", why)


# --- trend_state（mock okx_json）---
def fake_rows(closes):
    return [[str(1000 + i), "0", "0", "0", str(c), "0", "0", "0", "1"]
            for i, c in enumerate(closes)]


orig = cyc.okx_json
calls = {"n": 0}


def fake_okx(*args):
    calls["n"] += 1
    return fake_okx.rows


try:
    # 最新收盘 110，均线 100.2，偏离 +9.8% -> ('up', ~0.098)
    cyc._TREND_CACHE.clear()
    fake_okx.rows = fake_rows([110] + [100] * 59)
    cyc.okx_json = fake_okx
    trend, dist = cyc.trend_state("BTC-USDT-SWAP")
    check("最新价在均线上 -> up", trend, "up")
    check("偏离约 +9.8%", round(dist, 3), 0.098)
    # 缓存：第二次调用不重新拉数据
    cyc.trend_state("BTC-USDT-SWAP")
    check("15 分钟内复用缓存（只拉一次）", calls["n"], 1)
    # 最新收盘 90，均线 99.8，偏离 -9.8% -> ('down', ~-0.098)
    cyc._TREND_CACHE.clear()
    fake_okx.rows = fake_rows([90] + [100] * 59)
    trend, dist = cyc.trend_state("ETH-USDT-SWAP")
    check("最新价在均线下 -> down", trend, "down")
    check("偏离约 -9.8%", round(dist, 3), -0.098)
    # 最新收盘 100.2，均线 100.004，偏离 +0.2% -> ('up', ~0.002)，近均线
    cyc._TREND_CACHE.clear()
    fake_okx.rows = fake_rows([100.2] + [100] * 59)
    trend, dist = cyc.trend_state("ETH-USDT-SWAP")
    check("近均线仍判方向 up", trend, "up")
    check("偏离约 +0.2%", round(dist, 4), 0.002)
    # 数据不足 50 根 -> (None, None)
    cyc._TREND_CACHE.clear()
    fake_okx.rows = fake_rows([100] * 30)
    check("不足 50 根 -> (None, None)", cyc.trend_state("ETH-USDT-SWAP"), (None, None))
    # 查询失败 -> (None, None)
    cyc._TREND_CACHE.clear()
    fake_okx.rows = {}
    check("查询失败 -> (None, None)", cyc.trend_state("ETH-USDT-SWAP"), (None, None))
finally:
    cyc.okx_json = orig
    cyc._TREND_CACHE.clear()

print(f"\n{len(PASS)} 通过，{len(FAIL)} 失败：{FAIL}")


# --- next_bar_agrees（用户 2026-11-28 20:27 定“用上”：只拦反向，不抬门槛）---
def nbp(direction, bullish=40, bearish=40, neutral=20, unpredictable=False):
    return {"direction": direction,
            "probabilities": {"bullish": bullish, "bearish": bearish, "neutral": neutral},
            "unpredictable": unpredictable}


ok, _ = cyc.next_bar_agrees(nbp("bullish", 50, 30), True)
check("下根看多 + 做多 -> 通过", ok, True)
ok, _ = cyc.next_bar_agrees(nbp("bearish", 30, 50), False)
check("下根看空 + 做空 -> 通过", ok, True)
ok, _ = cyc.next_bar_agrees(nbp("bearish", 30, 50), True)
check("下根看空 + 做多 -> 否决", ok, False)
ok, _ = cyc.next_bar_agrees(nbp("bullish", 50, 30), False)
check("下根看多 + 做空 -> 否决", ok, False)
ok, _ = cyc.next_bar_agrees(nbp("neutral", 33, 33, 34), True)
check("下根中性 + 做多 -> 放行", ok, True)
ok, _ = cyc.next_bar_agrees(nbp("neutral", 33, 33, 34), False)
check("下根中性 + 做空 -> 放行", ok, True)
ok, _ = cyc.next_bar_agrees(nbp("bullish", 50, 30, unpredictable=True), False)
check("下根不可预测 -> 放行", ok, True)
ok, _ = cyc.next_bar_agrees(None, True)
check("无下根预期 -> 放行", ok, True)
ok, _ = cyc.next_bar_agrees({}, False)
check("空字典 -> 放行", ok, True)

# --- 下根 K 线豁免：限价单豁免，只拦市价对冲单（用户 2026-11-28 21:08）---
_orig_positions = cyc.positions
cyc.positions = lambda inst: [{"posSide": "long", "pos": 0.08}, {"posSide": "short", "pos": 0}]
check("只有多仓 + 做多 -> 不是对冲（限价豁免）", cyc._is_hedge_order("BTC-USDT-SWAP", True), False)
check("只有多仓 + 做空 -> 是对冲（市价拦）", cyc._is_hedge_order("BTC-USDT-SWAP", False), True)
cyc.positions = lambda inst: []
check("无仓 + 做多 -> 不是对冲", cyc._is_hedge_order("BTC-USDT-SWAP", True), False)
cyc.positions = lambda inst: None
check("查不到仓位 -> 保守按对冲算", cyc._is_hedge_order("BTC-USDT-SWAP", True), True)
cyc.positions = _orig_positions

print(f"\n{len(PASS)} 通过，{len(FAIL)} 失败：{FAIL}")
sys.exit(1 if FAIL else 0)
