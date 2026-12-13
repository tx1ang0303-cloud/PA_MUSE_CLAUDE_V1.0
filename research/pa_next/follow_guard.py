"""Optional protection in fixed original-unit cash, evaluated only at a traded close."""

from math import isfinite

from exits import grid, ratchet

FEE = 0.0019
MODES = ("flat", "trail", "bar")


class NetGuard:
    def __init__(self, mode, side, trigger, tick):
        if (
            mode not in MODES
            or type(side) is not int
            or side not in (-1, 1)
            or not all(isfinite(v) and v > 0 for v in (trigger, tick))
        ):
            raise ValueError("invalid protective rule")
        self.mode = mode
        self.side = side
        self.trigger = trigger
        self.tick = tick
        self.last = self.armed = self.changed = 0
        self.floor = self.high = 0.0
        self.qty = 1.0

    def observe(
        self,
        stamp,
        close,
        entry,
        gross,
        turnover,
        paid,
        reserve,
        left,
        old,
        *,
        pause_peak=False,
    ):
        if type(pause_peak) is not bool or (pause_peak and self.mode != "bar"):
            raise ValueError("optional pause applies only to the bar peak")
        if (
            type(stamp) is not int
            or stamp <= self.last
            or stamp % 60
            or not all(
                map(isfinite, (close, entry, gross, turnover, paid, reserve, old))
            )
            or min(close, entry, old) <= 0
            or turnover < entry - 1e-10 * entry
            or reserve < 0
            or left not in (0.5, 1)
            or left > self.qty
        ):
            raise ValueError("invalid net guard input")
        self.last = stamp
        self.qty = left
        d = self.side
        # All costs per original unit, including the executed portion of any half.
        realized = (
            gross
            - FEE * turnover
            - max(paid, 0.0)
            - reserve
            - left * self.trigger * 0.0005
        )
        net = realized + left * (d * (close - entry) - FEE * close)
        sample = not pause_peak and (self.mode != "bar" or stamp % 900 == 0)
        if not self.armed:
            if not sample or net < 2 * self.tick * left:
                return old
            self.armed = stamp
        if sample:
            self.high = max(self.high, net)
        if self.mode in ("trail", "bar"):
            self.floor = 0.5 * self.high
        price = (entry + d * (self.floor - realized) / left) / (1 - d * FEE)
        # If a prior partial profit alone covers the floor at every positive price,
        # a long needs no additional barrier.
        if price <= 0 and d == 1:
            return old
        if price <= 0:
            raise ValueError("infeasible short protection")
        proposed = grid(price, self.tick, d)
        if proposed <= 0:
            raise ValueError("infeasible price grid")
        result = ratchet(d, old, proposed)
        if result != old and not self.changed:
            self.changed = stamp
        return result
