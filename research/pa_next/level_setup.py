"""Closed-bar support/resistance retest and cost-adjusted space before the next level."""

from dataclasses import asdict
from decimal import Decimal as D
from math import isfinite

import numpy as np

from allocation import SplitPlan, money, quality
from structure import project
from verify_minute import require


def clearance(plan, parent):
    """Nearest level ahead, expressed per unit of stressed risk. No future prices."""
    require(
        type(plan) is SplitPlan
        and quality(plan) > 0
        and plan.symbol == parent["symbol"]
        and plan.market == parent["market"]
        and int(parent["end"]) < plan.end
    )
    levels = {
        k: money(parent[k])
        for k in ("a_high", "a_low", "b_high", "b_low", "b_close", "edge")
    }
    require(all(x.is_finite() and x > 0 for x in levels.values()))
    require(
        levels["a_high"] >= levels["a_low"]
        and levels["b_high"] >= levels["b_close"] >= levels["b_low"]
    )
    levels["b_mid"] = (levels["b_high"] + levels["b_low"]) / 2
    levels["first"] = money(plan.partial)
    d = plan.side
    x = money(plan.entry)
    distance, label, v = min(
        (d * (px - x), k, px) for k, px in levels.items() if d * (px - x) >= 0
    )
    cost = x * (1 + d * D("0.0005"))
    adverse = money(plan.stop) - d * D("0.001") * x
    risk = d * (x - adverse) + D("0.0014") * (x + adverse)
    require(risk > 0 and min(adverse, cost) > 0)
    net = d * (v - cost) - D("0.0019") * (cost + v)
    return {
        "level": label,
        "level_px": str(v),
        "distance": str(distance),
        "space": str(net / risk),
        "clear": int(net >= risk),
    }


def retest(p, edge, close, data, tick, *, owner):
    """Use the parent's original rejection side. A breakout cannot also be a retest."""
    require(
        type(p) is SplitPlan
        and owner == "system"
        and p.gate
        and quality(p) > 0
        and isfinite(tick)
        and tick > 0
    )
    require(data.ndim == 2 and data.shape[1] == 6)
    d = p.side
    level = d * money(edge)
    anchor = d * money(close)
    require(d * money(p.stop) < level < anchor < d * money(p.entry))
    start = 0
    low = None
    for i in range(1, 4 if p.exit_by else 8):
        end = p.end + 900 * i
        if p.exit_by and end + 1800 > p.exit_by:
            break
        block = data[15 * (i - 1) : 15 * i]
        if not len(block):
            break
        require(
            len(block) == 15
            and np.array_equal(block[:, 0], np.arange(end - 900, end, 60))
            and np.isfinite(block).all()
        )
        _, o, h, l, c, v = block.T
        require(
            np.all(
                (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (v >= 0)
            )
        )
        if v.min() == 0:
            break
        top = money(max(d * (h if d > 0 else l)))
        base = money(min(d * (l if d > 0 else h)))
        if top >= d * money(p.entry) or base <= d * money(p.stop):
            break
        a, b = d * money(o[0]), d * money(c[-1])
        if not start and 2 * base <= anchor + level:
            # The first passage from the parent close to halfway is itself a pullback.
            start = end
            low = base
        if start:
            low = min(low, base)
            if b > a and b > level and 2 * b >= top + base:
                enter = project(d * top, tick, d == 1, d)
                stop = project(d * low, tick, d == -1, -d)
                setup = "H2" if d == 1 else "L2"
                key = f"pa1/{p.market}/{p.symbol}/{end}/{setup}/{d}"
                q = SplitPlan(
                    key,
                    p.symbol,
                    p.market,
                    setup,
                    d,
                    end,
                    end + 900,
                    enter,
                    stop,
                    p.partial,
                    p.exit_by,
                    end,
                    p.end,
                    start,
                    end,
                    p.entry,
                    True,
                )
                return dict(
                    **asdict(q),
                    parent=p.key,
                    parent_time=p.end,
                    edge=float(edge),
                    bar=i,
                    wide=int(
                        d * (money(enter) - money(stop))
                        >= D(".0042") * (money(enter) + money(stop))
                    ),
                    score=quality(q),
                    family="retest",
                    reserved=0,
                    coverage=1,
                    direct=int(low <= level),
                    anchor=float(close),
                )
    return None
