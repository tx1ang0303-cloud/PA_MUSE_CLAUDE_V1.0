"""PA39. Child candles only. An old signal is a level to observe, not a position."""

from dataclasses import asdict
from decimal import Decimal

import numpy as np

from allocation import SplitPlan, money, quality
from structure import project
from verify_minute import require


def proposal(p, tick, i, attempts, highest, high, low, kind, start, end):
    reverse = kind != "hold"
    side = p.side * (-1 if reverse else 1)
    extreme = (low if reverse else high) * p.side
    back = (highest if reverse else low) * p.side
    enter = project(extreme, tick, side > 0, side)
    stop = project(back, tick, side < 0, -side)
    one = p.stop if reverse else p.partial
    two = (
        project(2 * money(p.stop) - money(p.entry), tick, side < 0)
        if reverse
        else p.target
    )
    setup = "range_failure" if reverse else ("H2" if side > 0 else "L2")
    key = f"pa1/{p.market}/{p.symbol}/{end}/{setup}/{side}"
    plan = SplitPlan(
        key,
        p.symbol,
        p.market,
        setup,
        side,
        end,
        end + 900,
        enter,
        stop,
        two,
        p.exit_by,
        end,
        p.end,
        start,
        end,
        one,
        True,
    )
    width = side * (money(enter) - money(stop))
    wide = width >= Decimal("0.0042") * (money(enter) + money(stop))
    return dict(
        **asdict(plan),
        edge=p.entry,
        parent=p.key,
        parent_time=p.end,
        first_cross=start,
        attempts=attempts,
        bar=i,
        wide=int(wide),
        score=quality(plan),
        family=kind,
        reserved=0,
        coverage=1,
    )


def observe(p, data, tick, *, owner):
    """Yield first qualifying candle for each pattern, without inspecting its execution."""
    require(
        owner == "system"
        and isinstance(p, SplitPlan)
        and p.gate
        and quality(p) > 0
        and np.isfinite(tick)
        and tick > 0
        and data.ndim == 2
        and data.shape[1] == 6
    )
    d = p.side
    edge = money(p.entry) * d
    prev = None
    first = tries = 0
    peak = None
    seen = set()
    for i in range(1, 4 if p.exit_by else 8):
        end = p.end + i * 900
        if p.exit_by and end + 1800 > p.exit_by:
            break
        w = data[(i - 1) * 15 : i * 15]
        if not len(w):
            break
        require(
            len(w) == 15
            and np.array_equal(w[:, 0], np.arange(end - 900, end, 60))
            and np.isfinite(w).all()
        )
        _t, o, h, l, c, v = w.T
        require(
            np.all(
                (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (v >= 0)
            )
        )
        if np.min(v) == 0:
            break
        a, b, x, y = [
            d * money(a)
            for a in (
                o[0],
                c[-1],
                max(h) if d > 0 else min(l),
                min(l) if d > 0 else max(h),
            )
        ]
        if x >= d * money(p.partial) or y <= d * money(p.stop):
            break
        touch = x >= edge
        if touch and (prev is None or prev < edge):
            tries += 1
            if not first:
                first = end
        if first:
            peak = x if peak is None else max(x, peak)
            failure = (
                touch
                and (prev is None or prev < edge)
                and b < a
                and b <= edge - money(tick)
                and 2 * b <= x + y
            )
            hold = (
                prev is not None
                and prev >= edge
                and a >= edge
                and y <= edge < b
                and b > a
                and 2 * b >= x + y
            )
            tests = []
            if failure:
                if "single" not in seen:
                    tests.append("single")
                if tries >= 2 and "double" not in seen:
                    tests.append("double")
            if hold and "hold" not in seen:
                tests.append("hold")
            if tests:
                seen.update(tests)
                yield proposal(
                    p, tick, i, tries, peak, x, y, "+".join(tests), first, end
                )
        prev = b
