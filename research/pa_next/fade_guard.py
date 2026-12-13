"""Trade-clock additions to PA53 for paper system orders. No price backfilling."""

from decimal import Decimal as D
from math import isfinite

from exits import grid, ratchet
from mid_guard import price
from step_guard import StepGuard

ARMS = (
    "fade_thin",
    "fade_pull",
    "fade_always",
    "fade_mid",
    "fade_select",
    "fade_tail",
    "fade_joint",
    "fade_delay",
    "fade_mix",
    "fade_safe",
    "fade_late",
)
SELECT = ("fade_select", "fade_joint", "fade_delay")
TAIL = ("fade_tail", "fade_joint", "fade_delay")


def safe_price(entry, d, tick, carry, reserve):
    # Charge the extra stop allowance on the actual proposed exit notional.
    debit = max(D(0), D(str(carry))) + D(str(reserve))
    signed = (D(str(entry)) * (d + D("0.0019")) + debit) / (1 - d * D("0.0024"))
    return grid(d * signed, tick, d)


class FadeGuard(StepGuard):
    def __init__(self, trial, p, tick):
        if trial not in ARMS:
            raise ValueError("unsupported paper overlay")
        super().__init__("step_follow", p, tick)
        self.label = trial
        self.first_clear = 0
        self.armed = ""
        self.peak_net = D(0)
        self.pending = None
        self.moves = []
        self.discards = 0

    def covered(self, mark, x):
        return x > 0 and self.side * (D(str(mark)) - D(str(x))) >= D(str(self.tick))

    def propose(self, t, mark, entry, funding, reserve, left, tp1):
        d, h = self.side, self.tick
        if left == 0.5:
            if not tp1 or self.label not in TAIL:
                return None
            own = price(entry, d, h, self.trigger, funding / left, reserve / left)
            if not self.covered(mark, own):
                return None
            level = grid((D(str(own)) + D(str(mark))) / 2, h, d)
            if self.covered(mark, level):
                return (t, "tail", level)
            return None
        if self.label == "fade_tail":
            return None
        c, e = D(str(mark)), D(str(entry))
        net = (
            d * (c - e)
            - D(".0014") * (c + e)
            - max(D(0), D(str(funding)))
            - D(str(reserve))
        )
        self.peak_net = max(net, self.peak_net)
        fair = price(entry, d, h, self.trigger, funding, reserve, True)
        if not self.covered(mark, fair):
            return None
        new = not self.first_clear
        self.first_clear = self.first_clear or t
        hard = price(entry, d, h, self.trigger, funding, reserve)
        if self.label in ("fade_safe", "fade_late"):
            fair = safe_price(entry, d, h, funding, reserve)
            if not self.covered(mark, fair):
                return None
        if not self.armed:
            if self.label == "fade_always":
                self.armed = "always"
            elif self.label in (
                "fade_mid",
                "fade_mix",
                "fade_safe",
                "fade_late",
            ) and 2 * d * (c - e) >= d * (D(str(self.half)) - e):
                self.armed = "half"
            elif (
                new
                and not self.covered(mark, hard)
                and self.label in ("fade_thin", "fade_mix", *SELECT)
            ):
                self.armed = "thin"
            elif 2 * net <= self.peak_net and self.label in ("fade_pull", *SELECT):
                self.armed = "pull"
        return (t, self.armed, fair) if self.armed else None

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        current = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        request = self.propose(t, mark, entry, funding, reserve, left, tp1)
        if self.label in ("fade_delay", "fade_late"):
            request, self.pending = self.pending, request
        if not request:
            return current
        observed, why, px = request
        if not isfinite(px) or px <= 0:
            raise ValueError("invalid stop")
        if (
            (why == "tail") != tp1
            or (left == 0.5 and not tp1)
            or not self.covered(mark, px)
        ):
            self.discards += 1
            return current
        after = ratchet(self.side, current, px)
        if after != current:
            self.moves.append([observed, t, why, px, current])
        return after

    def result(self):
        return dict(
            super().result(),
            trial=self.label,
            first_clear=self.first_clear,
            armed=self.armed,
            adjusted=self.moves,
            discarded54=self.discards,
        )
