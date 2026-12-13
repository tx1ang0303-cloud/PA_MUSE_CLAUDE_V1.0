"""Two independent pre-target prices for the existing legal halves. Offline only."""

from decimal import Decimal as D
from math import isfinite

from bar_protection import Protection
from exits import grid, ratchet
from mid_guard import price
from slice_guard import Slice

PAIRS = ("pair_floor", "pair_single", "pair_delay", "pair_buffer", "pair_booked")


def levels(mark, basis, tick, side):
    """Half of the net surplus, rounded toward profit with one tick clearance."""
    if (
        type(side) is not int
        or side not in (-1, 1)
        or not all(isfinite(x) and x > 0 for x in (mark, basis, tick))
    ):
        raise ValueError("bad pair inputs")
    ref, close, step = (D(str(x)) for x in (basis, mark, tick))
    if side * (close - ref) < 2 * step:
        return None
    half = grid((close + ref) / 2, tick, side)
    if side * (close - D(str(half))) < step:
        return None
    return half, basis


def booked_level(entry, sale, funding, reserve, side, tick):
    """Lock half of first-leg net, charging the entire known funding debit to it."""
    if (
        type(side) is not int
        or side not in (-1, 1)
        or not all(isfinite(x) for x in (entry, sale, funding, reserve, tick))
        or min(entry, sale, tick) <= 0
        or reserve < 0
    ):
        raise ValueError("invalid partial sale")
    e, s, f, r = (D(str(v)) for v in (entry, sale, funding, reserve))
    fee = D(".0014")
    booked = (side * (s - e) - fee * (e + s)) / 2 - max(D(0), f) - r
    if booked <= 0:
        return 0.0
    # Half-size residual may consume at most half of booked.
    return grid((e + side * (fee * e - booked)) / (1 - side * fee), tick, side)


class PairGuard(Slice):
    """Same quantity mutex, gap priority and TP1 runner as the PA49 control."""

    def __init__(self, rule, p, tick, risk):
        if rule not in PAIRS:
            raise ValueError("unknown pair rule")
        super().__init__("slice_sync", p, tick, risk)
        self.mode = rule
        self.base = self.booked = 0.0
        self.pending = None
        self.discarded = 0

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        # Skip Slice.close: that sets a different first-leg barrier.
        old = Protection.close(
            self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        if self.at and (tp1 or left != 0.5):
            raise ValueError("reused first half")
        if self.mode == "pair_booked" and self.at and t == self.at + 60:
            self.booked = booked_level(
                entry, self.cut_price, funding, reserve, self.side, self.tick
            )
            if self.booked:
                old = ratchet(self.side, old, self.booked)
        if self.milestone or tp1 or left < 1:
            self.pending = None
            return old
        d, h = self.side, self.tick
        basis = price(
            entry, d, h, self.trigger, funding, reserve, self.mode != "pair_buffer"
        )
        pair = levels(mark, basis, h, d)
        proposal = (t, *pair) if pair else None
        if self.mode == "pair_delay":
            proposal, self.pending = self.pending, proposal
        if proposal:
            ready, a, b = proposal
            if (
                t - ready != (60 if self.mode == "pair_delay" else 0)
                or d * (D(str(mark)) - D(str(a))) < D(str(h))
                or d * (basis - b) > 0
            ):
                self.discarded += 1
            else:
                upper = ratchet(d, self.barrier, a) if self.armed else a
                lower = ratchet(d, self.base, b) if self.armed else b
                if (upper, lower) != (self.barrier, self.base):
                    self.armed = self.armed or t
                    self.barrier, self.base = upper, lower
                    self.adjustments.append((t, ready, upper, lower))
        if self.mode in ("pair_single", "pair_booked") or not self.armed:
            return old
        return ratchet(d, old, self.base)

    def result(self):
        return dict(
            super().result(),
            pair_base=self.base,
            booked_level=self.booked,
            discarded=self.discarded,
        )
