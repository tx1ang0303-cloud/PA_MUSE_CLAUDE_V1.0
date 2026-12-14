"""Independent actual quantities on a causal PA89 runner, historical bars only."""

import hashlib
import json
from decimal import Decimal
from functools import partial
from pathlib import Path

import numpy as np

from cluster89_post import check as previous
from failure85_signal import Position
from swing87_engine import Journal, policy
from trend70_signals import snap
from verify_minute import require
from wave71_audit import close
from wave71_book import Book, run
from wave71_rank import FOUR

SIGNALS = ("divide", "tandem", "clock")
ARMS = ("base", "one", "near", "shelf", "third", "staged", "brake", "early", "blend")
LEVELS = ("near", "shelf", "staged", "blend")
THIRDS = ("third", "staged", "blend")
STOPS = ("brake", "early", "blend")
EPS = 1e-8


def check():
    previous()
    x = Path(__file__).with_name("tranche90_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(x.encode()).hexdigest()
        == "683f4c2db7803a680c898ba7b58859944d185b95bd6099a0de5fbc721c334b03"
    )


def intact(a, t, d):
    require(t % FOUR == 0 and d in (-1, 1))
    i = int(a[:, 0].searchsorted(t))
    x = a[max(0, i - 180 * 16) : i]
    if len(x) < 48 or x[-1, 0] != t - 900:
        return ()
    holes = np.flatnonzero(np.diff(x[:, 0]) != 900)
    if len(holes):
        x = x[holes[-1] + 1 :]
    if len(x) < 48:
        return ()
    b = x[len(x) % 16 :].reshape(-1, 16, 6)
    high = np.max(
        np.where(b[:, :, 5] > 0, d * b[:, :, 2 if d == 1 else 3], -np.inf), axis=1
    )
    valid = b[:, -1, 5] > 0
    block = valid[2:] & valid[1:-1] & valid[:-2]
    top = (high[1:-1] > high[:-2]) & (
        high[1:-1] > np.maximum.accumulate(high[::-1])[::-1][2:]
    )
    return tuple(
        (float(d * high[j]), int(b[j, 0, 0]))
        for j in np.flatnonzero(block & top)[::-1] + 1
    )


class Levels:
    def __init__(self, raw):
        self.raw = raw
        self.cache = {}

    def get(self, p):
        key = p.s, p.t, p.side
        if key not in self.cache:
            self.cache[key] = intact(self.raw[p.s][0], p.t, p.side)
        return self.cache[key]


def splittable(lots, spec):
    q = Decimal(str(lots)) / 4
    return q >= Decimal(str(spec["minSz"])) and q % Decimal(str(spec["lotSz"])) == 0


def limit_at(h, arm, levels):
    d = h.d
    if arm == "one":
        return snap(h.e + d * h.R, h.tick, d), 0
    if arm in LEVELS:
        least = 0.5 if arm == "near" else 1
        for level, time in levels:
            price = snap(level - d * h.tick, h.tick, -d)
            if (
                d * (price - h.e) >= least * h.R - 1e-9 * h.tick
                and d * (price - h.first) < -1e-7 * h.tick
                and price > 0
            ):
                return price, time
    return 0.0, 0


class Legs:
    """Runner stop evolves exactly as it would on the unmodified position.
    The account sees only realized and marked PnL of quantities actually held.
    """

    def __init__(self, p, rule, tick, sizing, *, arm, specs, levels):
        require(arm in ARMS)
        self.arm = arm
        self.h = Position(p, rule, tick, sizing)
        self.p = p
        self.tick = tick
        self.lots, self.u, self.risk, self.nominal = sizing
        self.d = p.side
        self.fee = rule.fee / 10000
        self.slip = 1 - self.d * rule.slip / 10000
        self.valid = arm in THIRDS and splittable(self.lots, specs[p.s])
        self.levels = levels
        self.mark = self.peak = self.cost = self.carry = self.gross = self.fraction = (
            0.0
        )
        self.first = self.pivot = self.halfstop = self.third = self.quarter = 0
        self.price = self.part = self.half_net = self.whole = 0
        self.reason = ""
        self.stops = []
        self.low = None
        self.n = 0

    @property
    def start(self):
        return self.h.start

    @property
    def tag(self):
        return self.h.tag

    @property
    def cash(self):
        return self.gross - self.cost - self.carry

    def net(self, x):
        return self.cash + self.fraction * self.u * (
            self.d * (x - self.h.e) - self.fee * x
        )

    def sell(self, x, q):
        require(0 < q <= self.fraction)
        self.gross += self.u * q * self.d * (x - self.h.e)
        self.cost += self.u * q * self.fee * x
        self.fraction -= q

    def half(self, end, x, reason):
        require(self.fraction == 1 and not self.reason)
        self.part = end
        self.price = x
        self.reason = reason
        self.sell(x, 0.5)
        self.half_net = (
            self.gross
            - 0.5 * (self.cost - self.fee * self.u * 0.5 * x + self.carry)
            - self.fee * self.u * 0.5 * x
        )

    def protect(self, t, r, real):
        h = self.h
        if self.arm not in STOPS or self.part or self.tag or h.cut or h.due:
            return
        end = t + h.rule.bar
        if t % 900 == 0:
            self.low = None
            self.n = 0
        if r is not None:
            self.n += 1
        if real:
            signed = self.d * r[3 if self.d > 0 else 2]
            self.low = signed if self.low is None else min(self.low, signed)
        if (
            not real
            or end % 900
            or self.n * h.rule.bar != 900
            or end - 900 <= self.start
        ):
            return
        if not h.be and not (self.arm == "early" and self.mark >= 0.5 * h.R * self.u):
            return
        x = snap(self.d * (self.low - self.tick), self.tick, -self.d)
        if x <= 0 or self.d * (x - h.stop) < self.tick * 0.99999:
            return
        if self.halfstop and self.d * (x - self.halfstop) < self.tick * 0.99999:
            return
        if self.net(x * self.slip) <= EPS or not h.room(x):
            return
        self.halfstop = x
        self.stops.append((int(end), x, float(h.stop), float(self.net(x * self.slip))))

    def step(self, t, r, rate, last=False):
        h = self.h
        was = self.start
        real = r is not None and r[5] > 0
        end = t + h.rule.bar
        if was:
            self.carry += self.d * rate * self.u * self.fraction * h.last
        old_stop = h.stop
        h.step(t, r, rate, last)
        if not self.start:
            return
        if not was:
            self.cost = self.fee * self.u * h.e
            self.fraction = 1.0
            self.first, self.pivot = limit_at(
                h, self.arm, self.levels.get(self.p) if self.arm in LEVELS else ()
            )
            if self.valid:
                self.third = snap(h.e + self.d * 3 * h.R, self.tick, self.d)
        d = self.d
        require(d * (h.stop - old_stop) >= -EPS)
        urgent = h.tag in ("crossed", "gap_stop")
        closed = urgent or h.tag in ("stop", "protected", "mark")
        if real:
            o = r[1]
            up, dn = (r[2], r[3]) if d > 0 else (r[3], r[2])
            if not was and h.intrabar:
                up = d * max(d * h.e, d * r[4])
            if not self.part:
                if h.part == end and h.trim == "defense":
                    self.half(end, h.partial, h.trim)
                elif (
                    was
                    and not urgent
                    and self.halfstop
                    and d * (self.halfstop - old_stop) > 0
                    and d * (dn - self.halfstop) <= 0
                ):
                    self.half(
                        end, d * min(d * o, d * self.halfstop) * self.slip, "brake"
                    )
                elif (
                    was
                    and not closed
                    and self.first
                    and d * (up - self.first) >= self.tick * 0.99999
                ):
                    self.half(end, self.first, "one" if self.arm == "one" else "pivot")
                elif h.part == end:
                    self.half(end, h.partial, h.trim)
            if (
                was
                and self.third > 0
                and not closed
                and not self.quarter
                and h.tp
                and h.tag != "recovery"
                and d * (up - self.third) >= self.tick * 0.99999
            ):
                require(self.part and self.fraction == 0.5)
                self.sell(self.third, 0.25)
                self.quarter = end
            if not closed and h.tag not in ("target", "recovery"):
                self.peak = max(self.peak, self.net(up))
        if self.tag:
            self.sell(h.x, self.fraction)
            self.mark = self.cash
            self.peak = max(self.peak, self.mark)
        else:
            self.mark = self.net(h.last)
            self.protect(t, r, real)
        if self.arm == "base" or (
            self.reason not in ("one", "pivot", "brake") and not self.quarter
        ):
            close(h.mark, self.mark)
            close(h.high, self.peak)

    def ledger(self):
        h = self.h
        require(self.tag and self.start and self.fraction == 0)
        ref = h.ledger()
        back = self.peak - self.cash if self.peak > 0 else 0.0
        profit = bool(self.part and self.half_net > EPS)
        keys = [
            "s",
            "m",
            "side",
            "t",
            "drive",
            "source",
            "entry",
            "stop",
            "score",
            "lots",
            "u",
            "risk",
            "nominal",
            "start",
            "fill",
            "end",
            "exit",
            "tag",
            "be",
            "tp",
            "floor",
            "trail",
            "gaps",
            "price_risk",
        ]
        return dict(
            **{k: ref[k] for k in keys},
            part=self.part,
            partial=self.price,
            trim=self.reason,
            quarter=self.quarter,
            third=self.third,
            limit=self.first,
            pivot=self.pivot,
            stops=json.dumps(self.stops, separators=(",", ":")),
            half_net=self.half_net,
            profit=int(profit),
            gross=self.gross,
            fees=self.cost,
            funding=self.carry,
            net=self.cash,
            peak=self.peak,
            back=back,
            ref_net=h.cash,
            ref_back=ref["back"],
            ref_part=h.part,
            ref_trim=h.trim,
            ref_price=h.partial,
            ref_fees=h.paid,
            ref_funding=h.carry,
            gain=self.cash - h.cash,
            change=back - ref["back"],
            crossed=int(bool(h.due)),
            extended=h.extended,
        )


def simulate(ps, data, specs, rates, lo, hi, kw, arm, levels, detail=False):
    pos = partial(Legs, arm=arm, specs=specs, levels=levels)
    return run(
        ps,
        data,
        specs,
        rates,
        policy("clock", ps, kw),
        lo,
        hi,
        book_type=Journal if detail else Book,
        trade_type=pos,
    )
