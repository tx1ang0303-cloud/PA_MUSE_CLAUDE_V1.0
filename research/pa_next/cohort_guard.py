"""Extra paper-only stop after the first target. No early or defensive activation."""

from decimal import Decimal as D
from math import isfinite

from cushion_guard import Cushion
from exits import grid, ratchet

TRAILS = ("cohort_bar", "cohort_close", "cohort_reversal")


def reversal(prior, now, side, candle):
    if type(side) is not int or side not in (-1, 1):
        raise ValueError("invalid direction")
    if prior is None or prior[0] + 60 != now:
        return False
    op, _, _, c = candle
    edge = prior[1][2 if side == 1 else 1]
    return side * (c - op) < 0 and side * (c - edge) < 0


def level(anchor, entry, tick, side, gross, turnover, funding, reserve):
    if (
        type(side) is not int
        or side not in (-1, 1)
        or not all(
            isfinite(v)
            for v in (anchor, entry, tick, gross, turnover, funding, reserve)
        )
        or min(anchor, entry, tick) <= 0
        or turnover <= entry
        or reserve < 0
    ):
        raise ValueError("invalid runner basis")
    a, e, h, g, v, f, b = [
        D(str(x)) for x in (anchor, entry, tick, gross, turnover, funding, reserve)
    ]
    proposed = grid(a - side * h, h, -side)
    x = D(str(proposed))
    if x <= 0:
        return None
    net = (
        g + side * (x - e) / 2 - D(".0019") * v - D(".0024") * x / 2 - max(D(0), f) - b
    )
    return proposed if net > D("1e-12") * e else None


class AfterTarget(Cushion):
    def __init__(self, trial, p, tick):
        if trial not in TRAILS:
            raise ValueError("unknown runner rule")
        super().__init__("cushion_cost", p, tick)
        self.kind = trial
        self.edits = []
        self.post = None

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        raw = self.raw
        previous = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        if not tp1 or left != 0.5:
            return previous
        last = self.post
        self.post = (t, raw)
        if self.kind == "cohort_reversal" and not reversal(last, t, self.side, raw):
            return previous
        anchor = raw[2 if self.side == 1 else 1] if self.kind == "cohort_bar" else mark
        x = level(
            anchor, entry, self.tick, self.side, gross, turnover, funding, reserve
        )
        if x is None:
            return previous
        final = ratchet(self.side, previous, x)
        if final != previous:
            self.edits.append(
                [t, mark, anchor, gross, turnover, funding, reserve, previous, final]
            )
        return final

    def result(self):
        return dict(super().result(), trial=self.kind, edits=self.edits)
