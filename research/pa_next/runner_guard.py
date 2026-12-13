"""A bounded post-TP1 extension. The first sale must have actually occurred."""

from decimal import ROUND_FLOOR
from decimal import Decimal as D
from math import isfinite

from cushion_guard import Cushion
from exits import grid, ratchet

ARMS = ("halves", "confirm", "fixed", "lock", "both")
PAIRED = {
    "halves": ("halves", "halves"),
    "confirm": ("halves", "confirm"),
    "fixed": ("halves", "fixed"),
    "lock": ("lock", "lock"),
    "both": ("lock", "both"),
}


def quantity(qty, lot, minimum):
    """The last part may round down. Never reduce the first half or leave dust."""
    if not all(isfinite(float(v)) and float(v) > 0 for v in (qty, lot, minimum)):
        raise ValueError("invalid sale size")
    q, t, m = (D(str(x)) for x in (qty, lot, minimum))
    first = q / 2
    if first % t or first < m:
        raise ValueError("invalid original half")
    last = (first / (2 * t)).to_integral_value(rounding=ROUND_FLOOR) * t
    if min(last, first - last) < m:
        last = D(0)
    return tuple(map(float, (first, first - last, last)))


def cover(px, tick, d):
    """Match a limit's proceeds after a 19 bp fee plus 5 bp on a stop."""
    if (
        d not in (-1, 1)
        or type(d) is not int
        or not all(isfinite(v) and v > 0 for v in (px, tick))
    ):
        raise ValueError("invalid price")
    rate = D(".0019") * d
    return grid(D(str(px)) * (1 - rate) / (1 - rate - D(".0005") * d), tick, d)


class Runner(Cushion):
    def __init__(self, trial, p, tick):
        if trial not in ("runner_" + a for a in ARMS[1:]):
            raise ValueError("unknown extension")
        super().__init__("cushion_cost", p, tick)
        self.variant = trial.removeprefix("runner_")
        self.second = p.target
        target = 2 * D(str(p.target)) - D(str(p.partial))
        if (
            not isfinite(p.target)
            or p.side * (p.target - p.partial) <= 0
            or min(p.target, tick) <= 0
        ):
            raise ValueError("invalid target")
        self.third = grid(target, tick, -p.side)
        self.can_extend = self.third >= tick and p.side * (self.third - p.target) > 0
        self.previous_bar = None
        self.ready = self.touched = 0
        self.levels = []

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        candle = self.raw
        opening = not self.sample
        current = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        d = self.side
        prev = self.previous_bar
        fav = candle[1 if d == 1 else 2]
        body = d * (mark - candle[0]) > 0
        self.previous_bar = None if opening else (t, d * fav, body)
        if not tp1 or left != 0.5:
            return current
        if self.ready and not self.touched and d * (fav - self.second) >= 0:
            self.touched = t
        if (
            not self.ready
            and self.can_extend
            and (
                self.variant == "fixed"
                or (
                    self.variant in ("both", "confirm")
                    and body
                    and prev
                    and prev[0] + 60 == t
                    and prev[2]
                    and d * mark > max(prev[1], d * self.half)
                )
            )
        ):
            self.ready = t
        lock = (
            self.variant in ("both", "lock")
            and d * (2 * D(str(mark)) - D(str(self.half)) - D(str(self.second))) >= 0
        )
        for name, price, needed in (
            ("first", self.half, lock or self.touched),
            ("second", self.second, self.touched),
        ):
            if not needed:
                continue
            level = cover(price, self.tick, d)
            if self.covered(mark, level):
                after = ratchet(d, current, level)
                if after != current:
                    self.levels.append([t, name, current, after])
                current = after
        return current

    def result(self):
        return dict(
            super().result(),
            trial="runner_" + self.variant,
            second=self.second,
            third=self.third,
            ready=self.ready,
            touched=self.touched,
            levels=self.levels,
        )
