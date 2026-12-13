"""One bounded pause of a discretionary loss trim. Offline, full size only."""

from dataclasses import dataclass
from math import isfinite

from exits import grid
from verify_minute import require


@dataclass
class Rebound:
    minutes: int
    d: int
    level: float
    tick: float
    take_bounce: bool = False
    checked: bool = False
    start: int = 0
    done: int = 0
    price: float = 0.0
    previous: float = 0.0
    barrier: float = 0.0
    last: float = 0.0
    reason: str = "none"

    def __post_init__(self):
        if (
            type(self.minutes) is not int
            or type(self.take_bounce) is not bool
            or self.take_bounce
            and self.minutes != 15
            or self.minutes not in (15, 30)
            or self.d not in (-1, 1)
            or not all(isfinite(p) and p > 0 for p in (self.level, self.tick))
        ):
            raise ValueError("invalid rebound trial")

    @property
    def waiting(self):
        return bool(self.start and not self.done)

    def finish(self, t, why):
        require(self.waiting and t >= self.start)
        self.done = t
        self.reason = why

    def opening(self, st, t, op, entry, left, first, gross, cost, paid, stop):
        # Hard stop, gap and scheduled market closure have priority in minute.walk.
        if self.waiting:
            require(left == 1 and first is None and not st.reduced)
            st.pending = False
            net = gross + self.d * (op - entry) - 2 * (cost + st.fee * op) - paid
            if net >= 0:
                self.finish(t, "recovered_open")
            elif (
                self.take_bounce
                and t < self.start + self.minutes * 60
                and self.d * (self.last - self.price) >= self.price * 0.0019
            ):
                self.finish(t, "bounce")
                st.reduced = t
                return True, stop
            elif (
                self.d * (self.last - self.level) < 0
                or t >= self.start + self.minutes * 60
            ):
                self.finish(
                    t, "broken" if self.d * (self.last - self.level) < 0 else "timeout"
                )
                st.reduced = t
                return True, stop
            return False, stop
        if not st.next_open(t, op, entry, left, first, gross, cost, paid):
            return False, stop
        if self.checked:
            return True, stop
        self.checked = True
        new = grid((op + stop) / 2 + self.d * entry * 0.0005, self.tick, self.d)
        if (
            st.cut_signal != t
            or self.d * (self.last - self.level) < 0
            or self.d * (op - self.level) < 0
            or self.d * (op - new) < self.tick * (1 - 1e-8)
        ):
            self.reason = "immediate"
            return True, stop
        require(self.d * (new - stop) > 0 and self.d * (2 * new - op - stop) >= 0)
        self.start = t
        self.previous = stop
        self.price = op
        self.barrier = new
        st.reduced = 0
        st.adverse_at = st.adverse_at or t
        return False, new

    def closed(self, t, c, net, first, st):
        self.last = c
        if not self.waiting:
            return
        st.pending = False
        if first is not None:
            self.finish(t, "target")
        elif net >= 0:
            self.finish(t, "recovered_close")

    def result(self, t):
        if self.waiting:
            self.finish(t, "exit")
        return dict(
            wait_start=self.start,
            wait_end=self.done,
            wait_reason=self.reason,
            wait_px=self.price,
            wait_old=self.previous,
            wait_stop=self.barrier,
        )
