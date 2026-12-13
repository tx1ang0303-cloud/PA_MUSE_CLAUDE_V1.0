"""PA66. Research only. A single time-bounded retest after a traded close."""

from dataclasses import dataclass
from decimal import Decimal as D
from hashlib import sha256
from math import isfinite
from pathlib import Path

from cohort_guard import AfterTarget
from equity_guard import lock
from exits import grid, ratchet
from ladder65_geometry import manifest as parent
from verify_minute import require
from window_order import Pending

METHODS = ("close", "paid", "twice", "lag", "reclaim")
STYLES = ("now", "now_guard", *METHODS, "paid_guard")


def manifest():
    parent()
    raw = (
        Path(__file__)
        .with_name("proof66_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "6e9176c5947a8e57bd69d86acdcbed4b1c622d5ab6debe3bcdf4071e43570588"
    )


def strong(side, candle):
    o, h, l, c = (D(str(p)) for p in candle)
    if (
        type(side) is not int
        or side not in (-1, 1)
        or not 0 < l <= min(o, c) <= max(o, c) <= h
    ):
        raise ValueError("bad follow-through bar")
    return side * (c - o) > 0 and side * (2 * c - h - l) > 0


class Combined(AfterTarget):
    """Expense-aware protection before any sale and after TP1, excluding trims."""

    def __init__(self, p, tick, trial):
        if trial not in ("proof66_protect", "proof66_turn"):
            raise ValueError("guard")
        self.confirmation_trial = trial
        super().__init__("cohort_close", p, tick)
        self.locks = []

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        impulse = self.confirmation_trial == "proof66_turn" and strong(
            self.side, self.raw
        )
        current = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        if left != 1 or tp1 or impulse:
            return current
        x = lock(mark, entry, self.tick, self.side, funding, reserve)
        if x is None:
            return current
        new = ratchet(self.side, current, x)
        if new != current:
            self.locks.append([t, mark, funding, reserve, current, new, self.armed])
        return new

    def result(self):
        return dict(super().result(), trial=self.confirmation_trial, locks=self.locks)


@dataclass(frozen=True)
class Receipt:
    code: str
    resolved: int
    touch: int = 0
    confirmed: int = 0
    armed: int = 0
    hit: int = 0
    broken: int = 0

    def reserve(self, p, cap):
        require(self.code != "open" and self.resolved <= p.expiry and cap > 0)
        return Pending(
            self.code,
            self.hit + 60 if self.hit else p.expiry,
            cap,
            0,
            self.hit,
            self.broken,
        )


def levels(p, tick):
    d = p.side
    if (
        type(d) is not int
        or d not in (-1, 1)
        or not all(
            isfinite(x) and x > 0 for x in (p.stop, p.partial, p.entry, p.target, tick)
        )
        or not d * p.stop < d * p.entry < d * p.partial < d * p.target
    ):
        raise ValueError("invalid price levels")
    fill = grid(p.entry * (1 + d * 0.0005), tick, -d)
    hurdle = grid(D(str(fill)) * (10000 + 19 * d) / (10000 - 24 * d), tick, d)
    if hurdle <= 0 or d * (fill - p.entry) < 0:
        raise ValueError("invalid cost level")
    return fill, hurdle


class Waiting:
    """Never consumes a future bar or releases an order on an inferred non-fill."""

    def __init__(self, p, tick, method, *, owner):
        if (
            method not in METHODS
            or owner != "system"
            or type(p.end) is not int
            or p.end <= 0
            or p.end % 60
            or p.expiry != p.end + 900
            or not p.gate
        ):
            raise ValueError("only gated 15-minute paper system entries")
        self.fill, self.hurdle = levels(p, tick)
        self.tick = tick
        self.p = p
        self.clock = p.end
        self.method = method
        self.touch = self.proof = self.arm = self.run = 0
        self.done = None

    def finish(self, name, hit=0, broken=0):
        self.done = Receipt(
            name, self.clock, self.touch, self.proof, self.arm, hit, broken
        )
        return self.done

    def update(self, row):
        if self.done is not None or len(row) != 6 or not all(map(isfinite, row)):
            raise ValueError("bad or stale print")
        t, o, h, l, c, v = row
        if t != self.clock or not 0 < l <= min(o, c) <= max(o, c) <= h or v < 0:
            raise ValueError("bar out of sequence")
        p = self.p
        d = p.side
        t = self.clock
        self.clock += 60
        if v > 0:
            fav, bad = (h, l) if d == 1 else (l, h)
            pierced = d * (p.entry - bad) >= self.tick * (1 - 1e-8)
            stopped = d * (bad - p.stop) <= 0
            spent = d * (fav - p.partial) >= 0
            through = d * (fav - p.entry) >= 0
            active = self.arm and self.arm <= t
            if active and self.method != "reclaim":
                if d * (o - p.partial) >= 0:
                    return self.finish("spent")
                # A resting order may already have filled before this bar's low.
                if pierced:
                    return self.finish("trigger", t)
                if spent:
                    return self.finish("spent")
            elif active and through:
                if d * (o - self.fill) > 0:
                    return self.finish("recollar")
                return self.finish("trigger", t)
            else:
                if stopped:
                    return self.finish("broken", broken=t)
                if spent:
                    return self.finish("spent")
                if through and not self.touch:
                    self.touch = t
                    if d * (o - self.fill) > 0:
                        return self.finish("collar")
                if self.proof:
                    if (
                        not self.arm
                        and self.method == "reclaim"
                        and pierced
                        and d * (c - p.entry) <= 0
                    ):
                        self.arm = t + 60
                elif self.touch:
                    ok = (
                        d * (c - p.entry) > 0
                        if self.method == "close"
                        else d * (c - self.hurdle) >= 0
                    )
                    self.run = self.run + 1 if ok else 0
                    if self.run >= (2 if self.method == "twice" else 1):
                        self.proof = t + 60
                        if self.method != "reclaim":
                            self.arm = self.proof + 60 * int(self.method == "lag")
        else:
            self.run = 0
        if self.clock == p.expiry:
            why = (
                "unconfirmed"
                if not self.proof
                else "expired"
                if self.arm and self.arm < p.expiry
                else "late"
                if self.arm
                else "no_reset"
            )
            return self.finish(why)
        return None


def decide(p, tick, method, rows, *, owner):
    w = Waiting(p, tick, method, owner=owner)
    for row in rows:
        result = w.update(row)
        if result is not None:
            return result
    raise ValueError("short confirmation history")
