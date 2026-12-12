"""Risk and profit floors for a paper position. Every price is per original unit."""

from dataclasses import dataclass
from math import isfinite

from exits import grid, ratchet


@dataclass
class Stages:
    side: int
    initial: float
    risk: float
    edge: float
    tick: float
    fee: float
    method: str = "trim"
    last: int = 0
    invalid: int = 0
    pending: bool = False
    reduced: int = 0
    high: float = 0.0
    floor: float | None = None

    def __post_init__(self):
        if (
            self.side not in (-1, 1)
            or not all(
                isfinite(x) and x > 0
                for x in (self.initial, self.risk, self.edge, self.tick, self.fee)
            )
            or self.fee >= 0.5
            or self.method not in ("trim", "milestone", "ladder", "minute_lock")
        ):
            raise ValueError("bad stage inputs")

    def next_open(self, t, price, entry, left, first, gross, cost, paid):
        if not self.pending:
            return False
        self.pending = False
        if self.reduced or first is not None or left != 1 or t < self.last:
            raise ValueError("duplicate or premature trim")
        pnl = gross + self.side * (price - entry) - 2 * (cost + self.fee * price) - paid
        if self.side * (price - self.edge) < 0 and pnl < 0:
            self.reduced = t
            return True
        return False

    def observe(
        self,
        stamp,
        mark,
        stressed,
        left,
        first,
        stop,
        entry,
        gross,
        cost,
        paid,
        extreme,
        closed_peak=None,
    ):
        if left not in (1.0, 0.5) or not all(
            isfinite(x) for x in (mark, stressed, stop, entry, gross, cost, paid)
        ):
            raise ValueError("invalid exposure")
        d = self.side
        if stamp % 900 == 0:
            self.invalid = (
                (self.invalid + 1 if self.last + 900 == stamp else 1)
                if d * (mark - self.edge) < 0
                else 0
            )
            self.last = stamp
            if (
                self.method == "trim"
                and left == 1
                and first is None
                and self.invalid >= 2
                and stressed <= -0.5 * self.risk
            ):
                self.pending = True
            self.high = max(self.high, stressed)
            if self.high >= self.risk:
                self.floor = max(self.floor or 0.0, 0.5 * self.high)
            elif (
                self.method in ("ladder", "minute_lock")
                and self.high >= 0.5 * self.risk
                and self.floor is None
            ):
                self.floor = -0.5 * self.risk
        if self.method == "minute_lock":
            if closed_peak is None or not isfinite(closed_peak) or closed_peak < 0:
                raise ValueError("invalid closed minute peak")
            if closed_peak >= self.risk:
                self.floor = max(self.floor or 0.0, 0.5 * closed_peak)
        new = stop
        if first is not None:
            part = 0.0
            if self.method != "trim":
                # Keep the half already realized after its stressed fees, before funding.
                part = gross - 2 * (cost - left * entry * self.fee)
            self.floor = max(0.0, self.floor or 0.0, part)
            if extreme is not None:
                new = ratchet(d, new, grid(extreme - d * self.tick, self.tick, -d))
        if self.floor is None:
            return new
        # Solve for liquidation price under double fees with a 5 bp exit cushion.
        gap = left * self.initial * 0.0005
        need = (self.floor + gap - gross + 2 * cost + max(0.0, paid)) / left
        barrier = grid((entry + d * need) / (1 - 2 * d * self.fee), self.tick, d)
        return ratchet(d, new, barrier)
