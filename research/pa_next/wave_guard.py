"""Post-entry wave confirmation. Positive signed prices point towards the target."""

from decimal import Decimal
from math import isfinite

from exits import grid, ratchet


class WaveTrail:
    def __init__(self, d, tick, start):
        if (
            type(d) is not int
            or d not in (-1, 1)
            or not isfinite(tick)
            or tick <= 0
            or type(start) is not int
            or start % 60
            or start <= 0
        ):
            raise ValueError("invalid wave parameters")
        self.d = d
        self.tick = tick
        self.last = start
        self.steps = []
        self.skips = 0
        self.raised = 0
        self.reset()

    def reset(self):
        self.buffer = []
        self.strong = False
        self.prior = None
        self.run = self.stale = 0
        self.peak = self.pull = self.pivot = None

    def candle(self, o, h, l, c):
        """A new extreme alone cannot start and finish a retracement."""
        prev = self.prior
        self.prior = (o, h, l, c)
        fresh = None
        if not prev:
            self.peak = h
            return fresh
        a, b, x, y = prev
        self.run = self.run + 1 if c < y else 0
        self.stale = 0 if h > self.peak else self.stale + 1
        if self.pull is not None:
            self.pull = min(self.pull, l)
            if c > self.peak and c > o:
                fresh = self.pivot = self.pull
                self.pull = None
        elif l < x or c < y:
            self.pull = l
        self.peak = max(self.peak, h)

        def upper(close, high, low):
            return 2 * Decimal(str(close)) >= Decimal(str(high)) + Decimal(str(low))

        if a < y and o < c and c > b and upper(y, b, x) and upper(c, h, l):
            self.strong = True
        if (
            self.run >= 2
            or self.stale >= 3
            or self.pivot is not None
            and c < self.pivot
        ):
            self.strong = False
            # Start a fresh reference after a broken wave, retaining any live stop.
            if self.pivot is not None and c < self.pivot:
                self.pivot = None
                self.pull = None
                self.peak = h
                self.stale = 0
        return fresh

    def push(self, t, o, h, l, c, old):
        if (
            type(t) is not int
            or t <= self.last
            or t % 60
            or not all(map(isfinite, (o, h, l, c, old)))
            or not 0 < l <= min(o, c) <= max(o, c) <= h
            or old <= 0
        ):
            raise ValueError("invalid wave observation")
        if t != self.last + 60:
            self.reset()
        self.last = t
        if not self.buffer and t % 300:
            return old
        d = self.d
        self.buffer.append((d * o, max(d * h, d * l), min(d * h, d * l), d * c))
        if (t + 60) % 300:
            return old
        if len(self.buffer) != 5:
            raise ValueError("incomplete wave")
        row = self.buffer
        self.buffer = []
        pivot = self.candle(
            row[0][0], max(z[1] for z in row), min(z[2] for z in row), row[-1][3]
        )
        candidate = None
        new = old
        if pivot is not None:
            value = Decimal(str(d * pivot)) - d * Decimal(str(self.tick))
            if value > 0:
                candidate = grid(value, self.tick, -d)
                if candidate > 0:
                    new = ratchet(d, old, candidate)
        self.raised += int(new != old)
        self.skips += int(self.strong and (t + 60) % 900 == 0)
        self.steps.append([t + 60, int(self.strong), candidate, float(old), float(new)])
        return new
