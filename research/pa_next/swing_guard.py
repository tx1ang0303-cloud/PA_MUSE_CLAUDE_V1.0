"""Confirmed pullback stop candidates for the paper system, before the first sale."""

from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite

from exits import grid


@dataclass
class Pullback:
    side: int
    tick: float
    start: int
    anchor: float | None = None
    prior: float | None = None
    low: float | None = None
    current: list = field(default_factory=list)
    last: int | None = None

    def __post_init__(self):
        if (
            type(self.side) is not int
            or self.side not in (-1, 1)
            or not isfinite(self.tick)
            or self.tick <= 0
            or type(self.start) is not int
            or self.start <= 0
            or self.start % 60
        ):
            raise ValueError("invalid pullback source")

    def reset(self):
        self.current.clear()
        self.anchor = self.prior = self.low = None

    def push(self, t, o, h, l, c, v):
        if (
            type(t) is not int
            or t % 60
            or t < self.start
            or self.last is not None
            and t <= self.last
        ):
            raise ValueError("minute sequence")
        if (
            not all(map(isfinite, (o, h, l, c, v)))
            or v < 0
            or v > 0
            and not 0 < l <= min(o, c) <= max(o, c) <= h
        ):
            raise ValueError("bar")
        if self.last is not None and t != self.last + 60:
            self.reset()
        self.last = t
        # The entry-minute high or low might have preceded entry. Require all 15 later observations.
        if t == self.start or (not self.current and t % 900):
            return None
        self.current.append((o, h, l, c, v))
        if (t + 60) % 900:
            return None
        block = self.current
        if (
            len(block) != 15
            or block[0][-1] <= 0
            or v <= 0
            or sum(row[-1] > 0 for row in block) < 12
        ):
            self.reset()
            return None
        self.current = []
        d = self.side
        hi = max(d * (r[1] if d == 1 else r[2]) for r in block if r[4] > 0)
        lo = min(d * (r[2] if d == 1 else r[1]) for r in block if r[4] > 0)
        proposal = None
        if self.prior is None:
            self.anchor = hi
        elif self.low is None:
            if lo < self.prior:
                # Even an outside bar cannot start and confirm the pullback at once.
                self.low = lo
                self.anchor = max(self.anchor, hi)
            else:
                self.anchor = max(self.anchor, hi)
        else:
            self.low = min(self.low, lo)
            if d * c > self.anchor and d * c > d * block[0][0]:
                price = float(Decimal(str(d * self.low)) - d * Decimal(str(self.tick)))
                if price > 0:
                    proposal = grid(price, self.tick, -d)
                self.low = None
                self.anchor = hi
        self.prior = lo
        return proposal
