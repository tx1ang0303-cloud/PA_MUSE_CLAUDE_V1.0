"""Fee-aware continuation protection. All changes follow a real traded close."""

from decimal import Decimal as D
from math import isfinite

from exits import grid, ratchet
from fade_guard import FadeGuard

POLICIES = ("cushion_cost", "cushion_stress", "cushion_confirm", "cushion_tail")


def barrier(entry, d, tick, carry, reserve, *, stress=False, left=1.0):
    if (
        type(d) is not int
        or d not in (-1, 1)
        or left not in (0.5, 1.0)
        or type(stress) is not bool
        or not all(isfinite(v) for v in (entry, tick, carry, reserve))
        or min(entry, tick) <= 0
        or reserve < 0
    ):
        raise ValueError("invalid protection costs")
    rate = D(".0019" if stress else ".0014")
    close_fee = rate + D(".0005")
    debt = (max(D(0), D(str(carry))) + D(str(reserve))) / D(str(left))
    level = (D(str(entry)) * (1 + d * rate) + d * debt) / (1 - d * close_fee)
    # An unfinanceable short stop has no legal positive price.
    if level < D(str(tick)):
        return None
    return grid(level, tick, d)


class Cushion(FadeGuard):
    def __init__(self, trial, p, tick):
        if trial not in POLICIES:
            raise ValueError("unknown paper protection")
        super().__init__("fade_mid", p, tick)
        self.policy = trial
        self.previous = None
        self.confirmed = 0
        self.upgrades = []

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        candle = self.raw
        opening = not self.sample
        current = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        d = self.side
        follow = bool(
            self.previous
            and self.previous[0] + 60 == t
            and d * mark > max(d * candle[0], self.previous[1])
        )
        self.previous = None if opening else (t, d * candle[1 if d == 1 else 2])
        tail = left == 0.5
        hard = self.policy == "cushion_stress" or tail
        if tail:
            if (
                not tp1
                or not follow
                or self.policy not in ("cushion_confirm", "cushion_tail")
            ):
                return current
        else:
            if self.armed != "half":
                return current
            if self.policy == "cushion_confirm":
                if follow and not self.confirmed:
                    self.confirmed = t
                if not self.confirmed:
                    return current
        floor = barrier(entry, d, self.tick, funding, reserve, stress=hard, left=left)
        if floor is None or not self.covered(mark, floor):
            return current
        level = (
            grid((D(str(floor)) + D(str(mark))) / 2, self.tick, d) if tail else floor
        )
        if not self.covered(mark, level):
            return current
        after = ratchet(d, current, level)
        if after != current:
            self.upgrades.append(
                [t, "tail" if tail else ("stress" if hard else "cost"), current, after]
            )
        return after

    def result(self):
        return dict(
            super().result(),
            trial=self.policy,
            confirmed56=self.confirmed,
            upgrades=self.upgrades,
        )
