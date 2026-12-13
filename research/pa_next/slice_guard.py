"""Pre-TP1 protection on legal halves of offline PA system orders only."""

from decimal import Decimal as D
from math import isfinite

from bar_protection import Protection
from exits import grid, ratchet
from mid_guard import price

SYNC = ("slice_sync", "slice_sync_buffer")
RULES = ("slice_flat", "slice_buffer", "slice_step", "slice_trail", *SYNC)


class Reference:
    """Stop tape only. Opening decisions and completed-minute decisions stay separate."""

    def __init__(self, key):
        self.key = key
        self.opened = {}
        self.closed = {}

    def record_open(self, stamp, stop):
        if stamp in self.opened:
            raise ValueError("duplicate opening")
        self.opened[stamp] = stop

    def append(self, row):
        end, _, _, level, *_ = row
        if end in self.closed:
            raise ValueError("duplicate close")
        self.closed[end] = level

    def tighten(self, at_open, t, side, current):
        levels = self.opened if at_open else self.closed
        if t not in levels:
            raise ValueError("missing paired stop")
        return ratchet(side, current, levels[t])


class Slice(Protection):
    def __init__(self, rule, p, tick, risk):
        if rule not in RULES or not isfinite(risk) or risk <= 0:
            raise ValueError("invalid half protection")
        super().__init__("runner", p.end, p.side, p.entry, tick)
        self.mode, self.risk = rule, risk
        self.armed = self.at = self.stepped = 0
        self.barrier = self.cut_price = self.best = 0.0
        self.adjustments = []
        self.milestone = False

    def reduce(self, t, op, adverse, stop):
        """Only called while full, before TP1. The tighter all-size stop wins."""
        if (
            not self.traded
            or self.last != t
            or self.left != 1
            or self.at
            or min(op, adverse, stop) <= 0
            or not all(map(isfinite, (op, adverse, stop)))
            or self.side * (op - adverse) < 0
        ):
            raise ValueError("invalid half-stop minute")
        d = self.side
        if (
            not self.armed
            or t < self.armed
            or d * (self.barrier - stop) <= 0
            or d * (adverse - self.barrier) > 0
        ):
            return None
        self.at = t
        self.cut_price = op if d * (op - self.barrier) <= 0 else self.barrier
        return self.cut_price

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        old = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        d, tick = self.side, self.tick
        if self.at and (tp1 or left != 0.5):
            raise ValueError("second sale or position growth")
        if self.milestone or tp1 or (left < 1 and not self.at):
            return old
        if left == 1 and self.mode != "slice_trail":
            px = price(
                entry,
                d,
                tick,
                self.trigger,
                funding,
                reserve,
                not self.mode.endswith("_buffer"),
            )
            if px <= 0 or not isfinite(px):
                raise ValueError("invalid half stop")
            if not self.armed and d * (D(str(mark)) - D(str(px))) >= D(str(tick)):
                self.armed = t
            if (
                self.armed
                and (not self.barrier or d * (px - self.barrier) > 0)
                and d * (mark - px) > 0
            ):
                self.barrier = px
                self.adjustments.append((t, px, mark, funding, reserve))

        if self.mode not in ("slice_step", "slice_trail"):
            return old
        fee, slip = 0.0019, 0.0005 * self.trigger
        debit = max(0.0, funding) + reserve
        net = (
            gross
            + left * (d * (mark - entry) - slip)
            - fee * (turnover + left * mark)
            - debit
        )
        self.best = max(self.best, net)
        if self.best < self.risk * 0.25:
            return old
        need = (self.best / 2 - gross + fee * turnover + debit) / left + slip
        level = grid((entry + d * need) / (1 - d * fee), tick, d)
        if level <= 0 or not isfinite(level):
            raise ValueError("invalid trailing price")
        if d * (level - old) > 0:
            self.stepped = self.stepped or t
        return ratchet(d, old, level)

    def result(self):
        return dict(
            super().result(),
            trial=self.mode,
            slice_arm=self.armed,
            slice_time=self.at,
            slice_px=self.cut_price,
            slice_stop=self.barrier,
            slice_step=self.stepped,
            slice_high=self.best,
            slice_log=self.adjustments,
        )
