"""美股时段门 in_us_session（2026-11-28 17:25 用户定：只在美股时段开新仓）。
美股常规时段 = 周一至周五 09:30-16:00 美东时间（EST/EDT 自动处理）。
北京时间对应 22:30-05:00（冬令时）/ 21:30-04:00（夏令时）。"""
import sys
from datetime import datetime, timezone

sys.path.insert(0, "/home/hatch/workspace/okx-demo-setup")
import auto_trade_cycle as cyc

PASS, FAIL = [], []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print(("PASS " if ok else "FAIL ") + name + f" | got={got} want={want}")


def U(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


# 2026-11-30 是周一，11 月美东为 EST（UTC-5）
check("周一 09:30 EST 开盘 -> 开", cyc.in_us_session(U(2026, 11, 30, 14, 30)), True)
check("周一 12:00 EST 盘中 -> 开", cyc.in_us_session(U(2026, 11, 30, 17, 0)), True)
check("周一 15:59 EST 盘尾 -> 开", cyc.in_us_session(U(2026, 11, 30, 20, 59)), True)
check("周一 16:00 EST 收盘 -> 关", cyc.in_us_session(U(2026, 11, 30, 21, 0)), False)
check("周一 08:30 EST 盘前 -> 关", cyc.in_us_session(U(2026, 11, 30, 13, 30)), False)
check("周五 09:30 EST -> 开", cyc.in_us_session(U(2026, 11, 27, 14, 30)), True)
check("周五 16:00 EST -> 关", cyc.in_us_session(U(2026, 11, 27, 21, 0)), False)
# 北京时间换算：周六 22:30 北京 = 周六 09:30 EST（周末）-> 关
check("周六 22:30 北京 -> 关", cyc.in_us_session(U(2026, 11, 28, 14, 30)), False)
# 周一 04:00 北京 = 周日 15:00 EST -> 关
check("周一 04:00 北京（周日美东）-> 关", cyc.in_us_session(U(2026, 11, 29, 20, 0)), False)
# 周二 04:00 北京 = 周一 15:00 EST（周一盘中）-> 开
check("周二 04:00 北京（周一盘中）-> 开", cyc.in_us_session(U(2026, 11, 30, 20, 0)), True)
# 周二 05:00 北京 = 周一 16:00 EST（刚收盘）-> 关
check("周二 05:00 北京（周一收盘）-> 关", cyc.in_us_session(U(2026, 11, 30, 21, 0)), False)
# 夏令时：2026-07-06 周一，EDT（UTC-4），21:30 北京 = 09:30 EDT -> 开
check("夏令时周一 21:30 北京 -> 开", cyc.in_us_session(U(2026, 7, 6, 13, 30)), True)
check("夏令时周一 04:00 北京（周日）-> 关", cyc.in_us_session(U(2026, 7, 5, 20, 0)), False)

# 选标：现在是周六美股休市，应沿用缓存不重排
sel = cyc.get_selection()
names = [s["symbol"] for s in sel]
check("休市时选标沿用缓存（SOXL+MSTR+NVDA）", names, ["SOXL", "MSTR", "NVDA"])

print(f"\n{len(PASS)} 通过，{len(FAIL)} 失败：{FAIL}")
sys.exit(1 if FAIL else 0)
