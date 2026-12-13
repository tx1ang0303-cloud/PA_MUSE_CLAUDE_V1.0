"""Stress assumptions for offline sizing and pending-order comparisons."""

from math import isfinite

from allocation import quality
from paper_size import PaperSize


def shock_rate(plan, gap):
    """Cost per reserved notional if the exit gaps past the ORIGINAL stop."""
    if type(gap) is not float or gap not in (0.01, 0.02) or not quality(plan):
        raise ValueError("invalid adverse scenario")
    d = plan.side
    entry = plan.entry * (1 + d * 0.0005)
    exit_level = plan.stop - d * gap * plan.entry
    if exit_level <= 0:
        raise ValueError("invalid adverse price")
    return (d * (entry - exit_level) + 0.0019 * (entry + exit_level)) / (
        plan.entry * 1.001
    )


def ceilings(block, held, caps, capital, *, sizing=PaperSize.CURRENT):
    if type(sizing) is not PaperSize:
        raise ValueError("Unknown offline sizing profile")
    if not isfinite(capital) or capital <= 0 or len(held) > 5 or not block:
        raise ValueError("bad capital or occupancy")
    used = sum(shock_rate(x.request.plan, 0.01) * x.margin for x in held)
    slots = max(1, min(5 - len(held), len(block)))
    budget = max(0.0, min(capital * sizing.single, (capital * 0.0125 - used) / slots))
    return {p.key: min(caps[p.key], budget / shock_rate(p, 0.01)) for p in block}


def swap_limit(p, old):
    # The exit fee makes the incremental loss slightly direction dependent.
    return min(
        shock_rate(old.request.plan, gap) * old.margin / shock_rate(p, gap)
        for gap in (0.01, 0.02)
    )
