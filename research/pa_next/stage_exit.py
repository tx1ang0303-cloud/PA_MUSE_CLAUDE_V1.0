"""Risk and profit floors for a paper position. Every price is per original unit."""

from dataclasses import dataclass
from math import isfinite

from exits import grid, ratchet

EARLY = ("pivot", "green", "half", "principal", "recover", "reserve")


def debit_rate(rates, stamp, d):
    """Previous eight hourly boundaries. A missing observation adds no assumed debit."""
    if (
        type(stamp) is not int
        or stamp <= 0
        or stamp % 60
        or type(d) is not int
        or d not in (-1, 1)
    ):
        raise ValueError("invalid funding clock")
    if stamp % 3600 < 2700:
        return 0.0
    hour = stamp // 3600 * 3600
    seen = [rates.get(hour - j * 3600, 0.0) for j in range(8)]
    if not all(map(isfinite, seen)):
        raise ValueError("invalid funding rate")
    return max([0.0] + [d * v for v in seen])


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
    adverse_at: int = 0
    overlay: str = "none"
    cut_signal: int = 0

    def __post_init__(self):
        if (
            self.side not in (-1, 1)
            or not all(
                isfinite(x) and x > 0
                for x in (self.initial, self.risk, self.edge, self.tick, self.fee)
            )
            or self.fee >= 0.5
            or self.overlay not in ("none", "cut", "flat", "both", "staged")
            or (self.overlay != "none" and self.method != "reserve")
            or self.method not in ("trim", "milestone", "ladder", "minute_lock", *EARLY)
        ):
            raise ValueError("bad stage inputs")

    def next_open(self, t, price, entry, left, first, gross, cost, paid):
        if not self.pending:
            return False
        self.pending = False
        if self.reduced or first is not None or left != 1 or t < self.last:
            raise ValueError("duplicate or premature trim")
        pnl = gross + self.side * (price - entry) - 2 * (cost + self.fee * price) - paid
        level = self.initial if self.overlay in ("cut", "both", "staged") else self.edge
        if self.side * (price - level) < 0 and pnl < 0:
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
        *,
        seasoned=False,
        reserve=0.0,
        held_seconds=0,
    ):
        if left not in (1.0, 0.5) or not all(
            isfinite(x) for x in (mark, stressed, stop, entry, gross, cost, paid)
        ):
            raise ValueError("invalid exposure")
        d = self.side
        if (
            not isfinite(reserve)
            or reserve < 0
            or (reserve > 0 and self.method != "reserve")
        ):
            raise ValueError("invalid reserve")
        if stamp % 900 == 0:
            if (
                self.overlay in ("cut", "both", "staged")
                and held_seconds >= 900
                and left == 1
                and first is None
                and d * (mark - self.initial) < 0
                and stressed <= -0.5 * self.risk
            ):
                self.pending = True
                self.cut_signal = stamp
            if (
                self.method in ("recover", "reserve")
                and seasoned is True
                and not self.adverse_at
                and left == 1
                and first is None
                and stressed <= -0.5 * self.risk
            ):
                self.adverse_at = stamp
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
                self.overlay == "staged"
                and first is None
                and stressed + min(0.0, paid) - reserve
                >= max(0.5 * self.risk, left * (self.initial * 0.0005 + 2 * self.tick))
            ):
                self.floor = max(0.0, self.floor or 0.0)
            elif (
                self.method in ("ladder", "minute_lock", *EARLY)
                and self.high >= 0.5 * self.risk
                and (self.floor is None or self.floor < -0.5 * self.risk)
            ):
                self.floor = -0.5 * self.risk
        if self.method in ("minute_lock", *EARLY):
            if closed_peak is None or not isfinite(closed_peak) or closed_peak < 0:
                raise ValueError("invalid closed minute peak")
            if closed_peak >= self.risk:
                if self.method in ("principal", "recover", "reserve"):
                    if first is None:
                        self.floor = max(self.floor or 0.0, 0.0)
                else:
                    self.floor = max(self.floor or 0.0, 0.5 * closed_peak)
        recovered = (
            self.method in ("recover", "reserve") and 0 < self.adverse_at < stamp
        )
        if (
            (
                self.method in ("green", "half")
                or recovered
                or self.overlay in ("flat", "both")
            )
            and first is None
            and (left == 1 or (self.overlay != "none" and self.reduced))
        ):
            trigger = self.initial * 0.0005 + 2 * self.tick
            if self.method == "half":
                trigger = max(trigger, 0.5 * self.risk)
            # Funding receipts are not used to justify a new floor.
            if self.overlay in ("flat", "both") or (
                self.overlay in ("cut", "staged") and self.reduced
            ):
                trigger = left * trigger + reserve
            if stressed + min(0.0, paid) >= trigger:
                self.floor = max(0.0, self.floor or 0.0)
        new = stop
        if first is not None:
            part = 0.0
            if self.method != "trim":
                # Keep the half already realized after its stressed fees, before funding.
                part = gross - 2 * (cost - left * entry * self.fee)
            # A prior defensive sale consumes the TP1 quantity. The target
            # touch alone does not guarantee recovery of the realized loss.
            if (
                self.overlay == "none"
                or not self.reduced
                or stressed + min(0.0, paid)
                >= left * (self.initial * 0.0005 + 2 * self.tick) + reserve
            ):
                self.floor = max(0.0, self.floor or 0.0, part)
            if extreme is not None:
                new = ratchet(d, new, grid(extreme - d * self.tick, self.tick, -d))
        if self.floor is None:
            return new
        # Solve for liquidation price under double fees with a 5 bp exit cushion.
        gap = left * self.initial * 0.0005
        need = (self.floor + gap - gross + 2 * cost + max(0.0, paid) + reserve) / left
        barrier = grid((entry + d * need) / (1 - 2 * d * self.fee), self.tick, d)
        return ratchet(d, new, barrier)

    def on_pullback(self, price, current, mark, entry, paid):
        if (
            self.method != "pivot"
            or not all(map(isfinite, (price, current, mark, entry, paid)))
            or min(entry, price, mark, current) <= 0
        ):
            raise ValueError("invalid structure stop")
        d = self.side
        cost = lambda px: (
            d * (px - entry) - 2 * self.fee * (entry + px) - max(0.0, paid)
        )
        if cost(mark) <= 0 or d * (price - current) <= 0 or d * (mark - price) <= 0:
            return current
        value = cost(price) - self.initial * 0.0005
        if value <= -self.risk or self.floor is not None and value <= self.floor:
            return current
        self.floor = value
        return price
