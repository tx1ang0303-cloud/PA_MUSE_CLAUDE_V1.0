"""One additional pre-sale barrier, calculated only after observing the current minute."""

from collections import deque
from math import isfinite

from exits import grid, ratchet

RULES = ("instant", "reject")
FEE = 0.0019


class PreSale:
    def __init__(self, rule, d, trigger, risk, tick):
        if (
            rule not in RULES
            or type(d) is not int
            or d not in (-1, 1)
            or not all(isfinite(v) and v > 0 for v in (trigger, risk, tick))
        ):
            raise ValueError("invalid guard")
        self.rule = rule
        self.d = d
        self.trigger = trigger
        self.risk = risk
        self.tick = tick
        self.armed = self.activated = self.changed = 0
        self.bars = deque(maxlen=10)
        self.last = 0

    def observe(self, stamp, start, bar, entry, paid, reserve, old):
        o, h, l, c = bar
        if (
            type(stamp) is not int
            or stamp % 60
            or stamp <= max(start, self.last)
            or not all(isfinite(v) and v > 0 for v in (o, h, l, c, entry, old))
            or l > min(o, c)
            or h < max(o, c)
            or not isfinite(paid)
            or not isfinite(reserve)
            or reserve < 0
        ):
            raise ValueError("invalid closed minute")
        if self.last + 60 != stamp:
            self.bars.clear()
        self.last = stamp
        if stamp > start + 60:
            self.bars.append(bar)
        d = self.d
        if not self.armed:
            net = d * (c - entry) - FEE * (entry + c) - max(0.0, paid) - reserve
            if net < self.risk / 2:
                return old
            self.armed = stamp
        if not self.activated:
            if self.rule == "reject":
                if stamp % 300 or len(self.bars) < 10 or self.armed > stamp - 300:
                    return old
                level = min(d * self.bars[j][2 if d == 1 else 1] for j in range(5))
                if d * c >= level or d * (c - self.bars[5][0]) >= 0:
                    return old
            self.activated = stamp
        need = max(0.0, paid) + reserve + self.trigger * 0.0005
        proposal = grid(
            (entry * (1 + d * FEE) + d * need) / (1 - d * FEE), self.tick, d
        )
        if proposal <= 0:
            raise ValueError("non-positive barrier")
        updated = ratchet(d, old, proposal)
        if updated != old and not self.changed:
            self.changed = stamp
        return updated
