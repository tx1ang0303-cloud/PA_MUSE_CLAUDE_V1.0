"""杠杆趋势/波动率因子测试（用户 2026-11-28 20:45：按趋势强弱和波动率调杠杆，上限 50x）。
覆盖：lev_multiplier（趋势因子 × 波动因子）、dynamic_leverage 的 mult 参数
（先乘倍数、再按信心降档、最后封顶/保底）。
运行：python3 -m pytest tests/test_leverage_factors.py -q
或 python3 tests/test_leverage_factors.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auto_trade_cycle import lev_multiplier  # noqa: E402
import pa_agent_bridge_live_soxl as bridge  # noqa: E402


def dynamic_leverage(*args, threshold=70, **kwargs):
    """按指定的满档信心门槛算杠杆（默认 70，即 2026-11-29 之前的原公式），用来测试公式本身。
    验证期的实际门槛（FULL_LEVERAGE_MIN_CONFIDENCE=101）另见文件末尾的测试。"""
    old = bridge.FULL_LEVERAGE_MIN_CONFIDENCE
    bridge.FULL_LEVERAGE_MIN_CONFIDENCE = threshold
    try:
        return bridge.dynamic_leverage(*args, **kwargs)
    finally:
        bridge.FULL_LEVERAGE_MIN_CONFIDENCE = old


def test_lev_multiplier_strong_trend_wide_stop():
    # 顺势强趋势（偏离 1.5%）+ 止损 2.5 个 ATR -> 1.2 * 1.2 = 1.44
    assert abs(lev_multiplier(True, 0.015, 0.002, 0.005) - 1.44) < 1e-9


def test_lev_multiplier_moderate_trend():
    # 顺势中等（0.7%）+ 止损 2.5 ATR -> 1.0 * 1.2 = 1.2
    assert abs(lev_multiplier(True, 0.007, 0.002, 0.005) - 1.2) < 1e-9


def test_lev_multiplier_weak_trend():
    # 顺势弱（0.2%）+ 止损 2.5 ATR -> 0.9 * 1.2 = 1.08
    assert abs(lev_multiplier(True, 0.002, 0.002, 0.005) - 1.08) < 1e-9


def test_lev_multiplier_counter_trend():
    # 逆势（弱，-0.2%）+ 止损 2.5 ATR -> 0.8 * 1.2 = 0.96
    assert abs(lev_multiplier(True, -0.002, 0.002, 0.005) - 0.96) < 1e-9


def test_lev_multiplier_tight_stop_vs_atr():
    # 顺势强 + 止损 0.5 个 ATR（止损在噪音内）-> 1.2 * 0.8 = 0.96
    assert abs(lev_multiplier(True, 0.015, 0.004, 0.002) - 0.96) < 1e-9


def test_lev_multiplier_no_data():
    # 趋势和波动率都无数据 -> 1.0（不调）
    assert lev_multiplier(True, None, None, 0.005) == 1.0
    # 只有趋势无数据时，波动因子仍生效（止损 2.5 个 ATR -> 1.0 * 1.2）
    assert abs(lev_multiplier(False, None, 0.002, 0.005) - 1.2) < 1e-9


def test_lev_multiplier_short_aligned():
    # 做空 + 趋势向下（dist 为负）= 顺势；偏离 1.5% + 止损 2.5 ATR -> 1.44
    assert abs(lev_multiplier(False, -0.015, 0.002, 0.005) - 1.44) < 1e-9


def test_dynamic_leverage_mult_cap():
    # 0.2% 多 50x，mult 1.44 -> 72，封顶 50
    assert dynamic_leverage(True, 100.0, 99.8, 80, mult=1.44) == "50"


def test_dynamic_leverage_mult_boost():
    # 0.5% 多 15x * 1.44 = 21.6 -> 21
    assert dynamic_leverage(True, 100.0, 99.5, 80, mult=1.44) == "36"   # r3.2：25 × 1.44


def test_dynamic_leverage_mult_reduce():
    # 0.5% 多 15x * 0.64 = 9.6 -> 9
    assert dynamic_leverage(True, 100.0, 99.5, 80, mult=0.64) == "16"   # r3.2：25 × 0.64


def test_dynamic_leverage_mult_floor():
    # 4% 多 3x * 0.64 = 1.92 -> 保底 3
    assert dynamic_leverage(True, 100.0, 96.0, 80, mult=0.64) == "3"    # 5 × 0.64 → 下限 3


def test_dynamic_leverage_mult_confidence():
    # 0.5% 多 15x，mult 1.0，信心 <70 -> 15*0.7 = 10
    assert dynamic_leverage(True, 100.0, 99.5, 60, mult=1.0) == "17"   # r3.2：25 × 0.7


def test_dynamic_leverage_mult_default():
    # 不传 mult 默认 1.0，与旧行为一致
    assert dynamic_leverage(True, 100.0, 99.5, 80) == "25"   # r3.2
    assert dynamic_leverage(False, 100.0, 99.5, 80) == "15"   # r3.16：空单降一档（0.5% 止损 25→15）


def test_validation_period_keeps_reduced_leverage():
    # 2026-11-29 审查：验证期满档门槛不可达，信心 80 也按 ×0.7，与改动前的实际杠杆一致
    assert bridge.FULL_LEVERAGE_MIN_CONFIDENCE > 100
    assert bridge.dynamic_leverage(True, 100.0, 99.5, 80) == "17"   # r3.2：25 × 0.7
    assert bridge.dynamic_leverage(True, 100.0, 99.5, 60) == "17"
    assert bridge.dynamic_leverage(False, 100.0, 99.5, 80) == "10"   # r3.16：空单降一档，15 × 0.7
    # 极紧止损仍封顶 50
    assert bridge.dynamic_leverage(True, 100.0, 99.8, 80, mult=1.44) == "50"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"{len(fns) - failed}/{len(fns)} 通过")
    raise SystemExit(1 if failed else 0)


# ── r3.2：档位上调 + 强平距离保护 ─────────────────────────────────────────────────────

def test_r32_tiers_and_liquidation_buffer():
    assert bridge.LONG_LEV_TIERS == ((0.003, 50), (0.01, 25), (0.02, 15), (0.035, 10), (1.0, 5))
    assert bridge.SHORT_LEV_TIERS == ((0.003, 25), (0.01, 15), (0.02, 10), (0.035, 5), (1.0, 3))   # r3.16：空单降一档
    for long in (True, False):
        for stop in (0.002, 0.003, 0.005, 0.01, 0.015, 0.02, 0.03, 0.035, 0.05):
            for mult in (0.64, 1.0, 1.44):
                lev = int(bridge.dynamic_leverage(long, 100.0, 100.0 * (1 - stop) if long else 100.0 * (1 + stop),
                                                  60, mult=mult))
                assert 1 <= lev <= 50
                # 强平距离（1/杠杆 − 1% 维持保证金）至少是止损距离的 3 倍
                assert 1.0 / lev - bridge.LIQ_MMR_ALLOWANCE >= 3 * stop - 1e-9, (long, stop, mult, lev)
    # 止损 3% 的多单：档位 10 × 1.44 × 0.7 = 10，强平保护封顶到 1/(0.09+0.01) = 10
    assert bridge.dynamic_leverage(True, 100.0, 97.0, 60, mult=1.44) == "10"
    # 止损 3.4%：档位 10 × 1.44 × 0.7 = 10，强平保护降到 1/(0.102+0.01) = 8
    assert bridge.dynamic_leverage(True, 100.0, 96.6, 60, mult=1.44) == "8"
