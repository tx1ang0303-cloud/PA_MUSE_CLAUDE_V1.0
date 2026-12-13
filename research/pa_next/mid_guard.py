"""Target-relative protection for a staged system position. Minute close decisions only."""

from decimal import Decimal as D
from math import isfinite

from bar_protection import Protection
from exits import grid, ratchet

MODES = ("mid_halfway", "mid_stair", "mid_failure", "mid_immediate", "mid_reclaim")


def price(entry, direction, tick, trigger, paid, reserve, immediate=False):
    """Solve net exit >= 0 for one full unscaled unit, rounding in favor of coverage."""
    fee = D("0.0014" if immediate else "0.0019")
    slip = D(0) if immediate else D("0.0005") * D(str(trigger))
    basis = D(str(entry))
    charge = fee * basis + max(D(0), D(str(paid))) + D(str(reserve)) + slip
    return grid((basis + direction * charge) / (1 - direction * fee), tick, direction)


class BeforeSale(Protection):
    def __init__(self, mode, p, tick):
        if (
            mode not in MODES
            or not all(isfinite(x) and x > 0 for x in (p.stop, p.partial))
            or min(p.side * (p.entry - p.stop), p.side * (p.partial - p.entry)) <= 0
        ):
            raise ValueError("invalid progress overlay")
        super().__init__("runner", p.end, p.side, p.entry, tick)
        self.mode = mode
        self.target = p.partial
        self.initial = p.stop
        self.quarter = self.lock = self.failure = self.market = self.moved = 0
        self.green_at = self.retrace = 0
        self.prior = None
        self.decisions = []

    def bar(self, t, adverse, volume):
        super().bar(t, adverse, volume)
        if self.traded and not (isfinite(adverse) and adverse > 0):
            raise ValueError("invalid adverse quote")
        self.adverse = adverse

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        old = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        if left < 1:
            return old
        d, h = self.side, self.tick
        room = d * (D(str(self.target)) - D(str(entry)))
        if (
            room <= 0
            or gross
            or abs(entry - turnover) > entry * 1e-9
            or d * (entry - self.initial) <= 0
        ):
            raise ValueError("unusable fill")
        change = d * (D(str(mark)) - D(str(entry)))
        fast = self.mode == "mid_immediate"
        basis = price(entry, d, h, self.trigger, funding, reserve, fast)
        if basis <= 0 or not isfinite(basis):
            raise ValueError("no valid breakeven")
        affordable = d * (D(str(mark)) - D(str(basis))) >= D(str(h))
        prior = self.prior
        net = change - D("0.0014") * (D(str(entry)) + D(str(mark))) - D(str(funding))
        self.prior = (t, self.adverse, net)
        if not self.lock:
            if self.mode == "mid_reclaim":
                if not self.green_at and net > 0:
                    self.green_at = t
                elif self.green_at and not self.retrace and not t % 900 and net <= 0:
                    self.retrace = t
                elif self.retrace and affordable:
                    self.lock = t
            elif affordable and (fast or 2 * change >= room):
                self.lock = t
            elif (
                self.mode == "mid_failure"
                and prior
                and prior[0] == t - 60
                and prior[2] > 0
                and d * (mark - prior[1]) < 0
            ):
                self.lock = self.failure = t
                if not affordable:
                    self.market = t
            elif self.mode == "mid_stair" and affordable and 4 * change >= room:
                self.quarter = self.quarter or t
        if not self.lock and not self.quarter:
            return old
        if self.market:
            # A through-price proposal only schedules the next open in minute.walk.
            proposal = grid(mark, h, d)
        elif self.lock:
            proposal = basis
        else:
            proposal = grid((D(str(self.initial)) + D(str(basis))) / 2, h, d)
        new = ratchet(d, old, proposal)
        if new != old:
            self.moved += 1
            self.decisions.append((t, old, new, mark, basis, funding, reserve))
        return new

    def result(self):
        return dict(
            super().result(),
            trial=self.mode,
            quarter=self.quarter,
            lock=self.lock,
            failure=self.failure,
            market_exit=self.market,
            moved=self.moved,
            green_at=self.green_at,
            retrace=self.retrace,
            decisions=self.decisions,
        )
