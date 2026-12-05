"""周末缺口交易模式（2026-11-29 r2.2 起币改为全天，美股时段外一律是 crypto；以下为历史说明：2026-11-28 20:07 用户定：周末只做 BTC、ETH；2026-11-29 01:08 用户定：周末也加到 3 个，BTC、ETH、SOL；2026-11-29 01:10 用户定：周末白天不交易，只在晚间来；2026-11-29 01:11 用户纠正：晚间到凌晨，不只到 24:00）。
模式：美股时段 stocks / 周末晚间 crypto / 其余 off。
周末缺口 = 周五 16:00 ET 收盘后 → 周一 09:30 ET 开盘前（北京时间周六 05:00 → 周一 22:30）；其中只有北京时间 18:00–次日 05:00 才开新仓（晚间+凌晨量大），其余周末白天只防护。"""
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, "/home/hatch/workspace/okx-demo-setup")
# 本脚本独立验证开启币种后的交易时段，V6 的默认暂停由 test_crypto_entry_switch 验证。
os.environ["PA_CRYPTO_ENABLED"] = "true"
import auto_trade_cycle as cyc

PASS, FAIL = [], []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print(("PASS " if ok else "FAIL ") + name + f" | got={got} want={want}")


def U(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


# 2026-11-27 周五，11-30 周一；11 月美东 EST（UTC-5）；北京时间 = UTC+8
check("提前收盘日 12:59 EST（盘中）-> stocks", cyc.trading_mode(U(2026, 11, 27, 17, 59)), "stocks")
check("提前收盘日 13:00 EST（收盘）-> crypto", cyc.trading_mode(U(2026, 11, 27, 18, 0)), "crypto")
check("周五 20:00 EST（北京周六 09:00 白天）-> crypto（r2.2 起币全天）", cyc.trading_mode(U(2026, 11, 28, 1, 0)), "crypto")
check("周六 10:00 UTC（北京 18:00 晚间开始）-> crypto", cyc.trading_mode(U(2026, 11, 28, 10, 0)), "crypto")
check("周六 09:59 UTC（北京 17:59 白天）-> crypto（r2.2 起币全天）", cyc.trading_mode(U(2026, 11, 28, 9, 59)), "crypto")
check("周六 09:30 EST（北京 22:30 晚间）-> crypto", cyc.trading_mode(U(2026, 11, 28, 14, 30)), "crypto")
check("周六 22:30 北京（周六 09:30 EST）-> crypto", cyc.trading_mode(U(2026, 11, 28, 14, 30)), "crypto")
check("周日 10:00 UTC（北京 18:00 晚间开始）-> crypto", cyc.trading_mode(U(2026, 11, 29, 10, 0)), "crypto")
check("周日 12:00 EST（北京周一 01:00 凌晨）-> crypto", cyc.trading_mode(U(2026, 11, 29, 17, 0)), "crypto")
check("周日 20:59 UTC（北京周一 04:59 凌晨）-> crypto", cyc.trading_mode(U(2026, 11, 29, 20, 59)), "crypto")
check("周日 21:00 UTC（北京周一 05:00 晚间结束）-> crypto（r2.2 起币全天）", cyc.trading_mode(U(2026, 11, 29, 21, 0)), "crypto")
check("周一 00:00 EST（北京 13:00 白天）-> crypto（r2.2 起币全天）", cyc.trading_mode(U(2026, 11, 30, 5, 0)), "crypto")
check("周一 09:00 EST（北京 22:00 晚间，开盘前）-> crypto", cyc.trading_mode(U(2026, 11, 30, 14, 0)), "crypto")
check("周一 09:30 EST（开盘）-> stocks", cyc.trading_mode(U(2026, 11, 30, 14, 30)), "stocks")
check("周一 12:00 EST -> stocks", cyc.trading_mode(U(2026, 11, 30, 17, 0)), "stocks")
check("周一 16:00 EST（收盘后工作日晚）-> crypto（r2.2 起币全天）", cyc.trading_mode(U(2026, 11, 30, 21, 0)), "crypto")
check("周二 03:00 EST（工作日盘外）-> crypto（r2.2 起币全天）", cyc.trading_mode(U(2026, 12, 1, 8, 0)), "crypto")
check("周二 12:00 EST -> stocks", cyc.trading_mode(U(2026, 12, 1, 17, 0)), "stocks")

# 选标：crypto 模式固定 BTC、ETH、SOL（用户 2026-11-29 01:08 定：周末也加到 3 个）
names = [s["symbol"] for s in cyc.get_selection("crypto")]
check("crypto 模式选标 = BTC、ETH、SOL", names, ["BTC", "ETH", "SOL"])
# 池内规格齐全（桥接/防护用）
for n in ("BTC", "ETH", "SOL"):
    s = cyc.POOL_BY_SYMBOL[n]
    check(f"{n} 池内有 lot/tick/保证金",
          (s["lot_sz"] > 0 and s["tick_sz"] > 0
           and s["long_margin"] == 100.0 and s["short_margin"] == 50.0), True)

print(f"\n{len(PASS)} 通过，{len(FAIL)} 失败：{FAIL}")
sys.exit(1 if FAIL else 0)
