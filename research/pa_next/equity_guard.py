"""Additional research stop. Use only a completed trade minute before any sale."""

from decimal import Decimal as D
from math import isfinite

from cushion_guard import Cushion
from exits import grid, ratchet

MODES = ("equity_mid", "equity_pre")


def lock(mark, entry, tick, side, funding, reserve):
    """Net at the stop is at least half stressed liquidation at this mark, barring gaps."""
    if (
        type(side) is not int
        or side not in (-1, 1)
        or not all(isfinite(v) for v in (mark, entry, tick, funding, reserve))
        or min(mark, entry, tick) <= 0
        or reserve < 0
    ):
        raise ValueError("invalid lock inputs")
    c, e, h, carry, pad = (D(str(x)) for x in (mark, entry, tick, funding, reserve))
    base = e * (1 + side * D(".0019")) + side * (max(D(0), carry) + pad)
    factor = 1 - side * D(".0024")
    if base <= 0 or side * (factor * c - base) <= 0:
        return None
    level = grid((c + base / factor) / 2, h, side)
    if level <= 0 or side * (c - D(str(level))) < h:
        return None
    return level


class EquityGuard(Cushion):
    def __init__(self, mode, p, tick):
        if mode not in MODES:
            raise ValueError("unknown protection rule")
        super().__init__("cushion_cost", p, tick)
        self.kind = mode
        self.locks = []

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        current = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        if left != 1 or tp1 or self.kind == "equity_mid" and self.armed != "half":
            return current
        level = lock(mark, entry, self.tick, self.side, funding, reserve)
        if level is None:
            return current
        new = ratchet(self.side, current, level)
        if new != current:
            self.locks.append([t, mark, funding, reserve, current, new, self.armed])
        return new

    def result(self):
        return dict(super().result(), trial=self.kind, locks=self.locks)
