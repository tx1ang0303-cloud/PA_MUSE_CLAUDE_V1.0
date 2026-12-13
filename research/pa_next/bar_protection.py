"""Two explicit, optional levels of protection for paper system orders."""

from decimal import Decimal
from math import isfinite

from exits import grid, ratchet

FOLLOW_UP = ("runner", "weak_runner")
TRIALS = ("bar_only", "floor_only", "bar_floor", "early", *FOLLOW_UP)


class Protection:
    """Use only traded prices already seen. A stop is never a retroactive fill."""

    def __init__(self, trial, signal, side, trigger, tick):
        if (
            trial not in TRIALS
            or type(signal) is not int
            or signal <= 0
            or signal % 900
            or type(side) is not int
            or side not in (-1, 1)
            or not all(isfinite(v) and v > 0 for v in (trigger, tick))
        ):
            raise ValueError("invalid stop trial")
        self.trial, self.signal, self.side = trial, signal, side
        self.tick, self.trigger = tick, trigger
        self.last = signal - 60
        self.n = 0
        self.edge = None
        self.sample = 0
        self.traded = False
        self.left = 1.0
        self.at_bar = self.early = self.flat = self.runner = self.updates = 0
        self.high = 0.0

    def bar(self, t, adverse, volume):
        if (
            type(t) is not int
            or t % 60
            or t <= self.last
            or not isfinite(volume)
            or volume < 0
        ):
            raise ValueError("invalid protection clock")
        self.last = t
        self.traded = volume > 0
        if volume > 0 and t < self.signal + 900:
            if not isfinite(adverse) or adverse <= 0:
                raise ValueError("missing extreme")
            self.n += 1
            self.edge = (
                adverse
                if self.edge is None
                else ratchet(-self.side, self.edge, adverse)
            )

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        if (
            t != self.last + 60
            or t <= self.sample
            or left not in (1.0, 0.5)
            or left > self.left
            or type(tp1) is not bool
            or (tp1 and left != 0.5)
            or not all(
                isfinite(v)
                for v in (mark, entry, gross, turnover, funding, reserve, stop)
            )
            or min(mark, entry, stop) <= 0
            or reserve < 0
            or turnover < entry * (1 - 1e-10)
        ):
            raise ValueError("invalid traded close")
        if not self.traded:
            raise ValueError("cannot arm from an untraded minute")
        self.sample, self.left = t, left
        d, h = self.side, self.tick
        new = stop
        use_bar = self.trial not in ("floor_only", "runner") and (
            self.trial != "weak_runner" or d * (mark - entry) <= 0
        )
        if use_bar and t == self.signal + 900 and self.n == 15:
            price = grid(Decimal(str(self.edge)) - d * Decimal(str(h)), h, -d)
            if price > 0 and d * (price - new) > 0:
                self.at_bar = t
                new = price
        if self.trial != "bar_only" and (self.trial not in FOLLOW_UP or left == 0.5):
            # Solve for net over BOTH pieces after fees. A reduced loser must
            # recover the realized debit. Do not finance a stop with credits.
            def level(fee, slip, floor=0.0, runner=False):
                booked = 0.0 if runner else gross
                prior = entry * left if runner else turnover
                need = (
                    floor - booked + fee * prior + max(0.0, funding) + reserve
                ) / left + slip * self.trigger
                return grid((entry + d * need) / (1 - d * fee), h, d)

            def can_arm(price):
                return price > 0 and d * (mark - price) >= h * (1 - 1e-8)

            if self.trial == "early":
                px = level(0.0014, 0.0)
                if not self.early and can_arm(px):
                    self.early = t
                if self.early and px > 0:
                    new = ratchet(d, new, px)
            fee = 0.0019
            slip = 0.0005
            px = level(fee, slip)
            if not self.flat and can_arm(px):
                self.flat = t
            if self.flat and px > 0:
                new = ratchet(d, new, px)
            if tp1:
                # Only a real sale at TP1 qualifies. A defensive reduction
                # followed by a target touch is not a realized target sale.
                self.runner = self.runner or t
                net = (
                    gross
                    + left * (d * (mark - entry) - slip * self.trigger)
                    - fee * (turnover + left * mark)
                    - max(0.0, funding)
                    - reserve
                )
                self.high = max(self.high, net)
                for px in (
                    level(fee, slip, runner=True),
                    level(fee, slip, self.high / 2),
                ):
                    if px > 0:
                        new = ratchet(d, new, px)
        if not isfinite(new) or new <= 0 or d * (new - stop) < 0:
            raise ValueError("bad ratchet")
        self.updates += int(new != stop)
        return new

    def result(self):
        return {
            "trial": self.trial,
            "bar_at": self.at_bar,
            "soft_at": self.early,
            "flat_at": self.flat,
            "runner_at": self.runner,
            "changed": self.updates,
            "runner_high": self.high,
        }
