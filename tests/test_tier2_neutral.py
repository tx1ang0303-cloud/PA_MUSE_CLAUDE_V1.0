"""Tier 2a 预期检查：中性放行，只拦反向（2026-11-28 16:52 用户定）。"""
import sys

sys.path.insert(0, "/home/hatch/workspace/okx-demo-setup")
import auto_trade_cycle as cyc

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(("PASS " if ok else "FAIL ") + name + (f" | {detail}" if detail else ""))


def s2dec(direction):
    return {"next_cycle_prediction": {"direction": direction}}


# 做空计划：下一周期 neutral -> 放行（16:39 的 MSTR 做空就是这个情况）
ok, why = cyc.expectation_agrees({}, s2dec("neutral"), is_long=False)
check("做空计划 + 预期中性 -> 放行", ok, why)
# 做多计划：下一周期 neutral -> 放行
ok, why = cyc.expectation_agrees({}, s2dec("neutral"), is_long=True)
check("做多计划 + 预期中性 -> 放行", ok, why)
# 做空计划：下一周期 bullish -> 反向，拦住
ok, why = cyc.expectation_agrees({}, s2dec("bullish"), is_long=False)
check("做空计划 + 预期看涨 -> 拦住", not ok, why)
# 做多计划：下一周期 bearish -> 反向，拦住
ok, why = cyc.expectation_agrees({}, s2dec("bearish"), is_long=True)
check("做多计划 + 预期看跌 -> 拦住", not ok, why)
# 同向仍放行
ok, why = cyc.expectation_agrees({}, s2dec("bearish"), is_long=False)
check("做空计划 + 预期看跌 -> 放行", ok, why)
# 预期缺失 -> 不反对，放行
ok, why = cyc.expectation_agrees({}, {}, is_long=True)
check("预期缺失 -> 放行", ok, why)
# 主方向反向仍拦住（中性放行只针对下一周期）
ok, why = cyc.expectation_agrees(
    {"trend_context": {"primary_direction": "bearish"}},
    s2dec("neutral"), is_long=True)
check("主方向反向仍拦住", not ok, why)

print(f"\n{len(PASS)} 通过，{len(FAIL)} 失败：{FAIL}")
sys.exit(1 if FAIL else 0)
