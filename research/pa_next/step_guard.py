"""Causal continuation stops for bounded offline system orders only."""

from decimal import Decimal as D
from math import isfinite

from bar_protection import Protection
from exits import grid, ratchet
from mid_guard import price

STEPS = (
    "step_pre",
    "step_post",
    "step_both",
    "step_cover",
    "step_cost_pre",
    "step_follow",
)


class Sequence:
    """Signed prices. Start a fresh segment on an observed discontinuity."""

    def __init__(self):
        self.stamp = 0
        self.pull = None
        self.top = None

    def ingest(self, t, o, h, l, c):
        if (
            type(t) is not int
            or t <= self.stamp
            or t % 60
            or not all(isfinite(x) for x in (o, h, l, c))
            or not l <= min(o, c) <= max(o, c) <= h
        ):
            raise ValueError("bad sequence")
        found = None
        if self.top is None or t != self.stamp + 60:
            self.top = h
            self.pull = None
        else:
            if self.pull is not None:
                self.pull = min(l, self.pull)
                if c > self.top and c > o:
                    found = self.pull
                    self.pull = None
            elif c < self.close and l < self.low:
                self.pull = l
            self.top = max(h, self.top)
        self.stamp, self.close, self.low = t, c, l
        return found


class StepGuard(Protection):
    def __init__(self, mode, p, tick):
        if (
            mode not in STEPS
            or not isfinite(p.partial)
            or p.side * (p.partial - p.entry) <= 0
        ):
            raise ValueError("invalid step trial")
        super().__init__("runner", p.end, p.side, p.entry, tick)
        self.mode = mode
        self.half = p.partial
        self.sequence = Sequence()
        self.steps = []
        self.locked = False
        self.raw = None

    def candle(self, t, o, h, l, c):
        if (
            not self.traded
            or t != self.last
            or self.raw is not None
            or not all(isfinite(x) for x in (o, h, l, c))
            or not 0 < l <= min(o, c) <= max(o, c) <= h
        ):
            raise ValueError("invalid traded minute")
        self.raw = (o, h, l, c)

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        if not self.raw or self.raw[-1] != mark:
            raise ValueError("missing step candle")
        first = not self.sample
        first_post = tp1 and not self.runner
        old = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        o, h, l, c = self.raw
        self.raw = None
        if (
            left < 1
            and not tp1
            or tp1
            and self.mode in ("step_pre", "step_cost_pre")
            or not tp1
            and self.mode == "step_post"
        ):
            return old
        d, b = self.side, self.tick
        new = old

        def valid(x):
            return x > 0 and d * (D(str(c)) - D(str(x))) >= D(str(b))

        def apply(reason, raw, x):
            nonlocal new
            if not valid(x):
                return
            after = ratchet(d, new, x)
            self.steps.append(
                [t, reason, float(raw), float(x), float(new), float(after)]
            )
            new = after

        if tp1 and not self.locked and self.mode != "step_follow":
            px = grid(self.half, b, d)
            if valid(px):
                apply("target", self.half, px)
                self.locked = True
        if first_post:
            self.sequence = Sequence()
        if not first and not first_post:
            pivot = self.sequence.ingest(
                t, d * o, max(d * h, d * l), min(d * h, d * l), d * c
            )
            if pivot is not None:
                x = grid(D(str(d * pivot)) - d * D(str(b)), b, -d)
                apply("after" if tp1 else "before", d * pivot, x)
                if not tp1 and self.mode in (
                    "step_cover",
                    "step_cost_pre",
                    "step_follow",
                ):
                    basis = price(entry, d, b, self.trigger, funding, reserve)
                    apply("cost", basis, basis)
        return new

    def result(self):
        return dict(super().result(), trial=self.mode, steps=self.steps)
