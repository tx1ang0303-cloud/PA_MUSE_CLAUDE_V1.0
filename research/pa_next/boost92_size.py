"""PA92. A new leg is optional and can never increase the original risk allocation."""

from dataclasses import asdict, dataclass
from decimal import Decimal
from hashlib import sha256
from math import floor, isfinite
from pathlib import Path

from scale81_size import SLIP, shock
from swing87_engine import Journal
from trend70_signals import snap
from trend91_signal import check as parent
from verify_minute import require

ARMS = ("bank", "press", "resume", "lite")


def check():
    parent()
    b = Path(__file__).with_name("boost92_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(b.encode()).hexdigest()
        == "05f9944eb5b84347eab710fb4df66358b985925bb26574e0d1fd5bc9d7d42831"
    )


@dataclass
class Ticket:
    status: str = "waiting"
    signal: int = 0
    quote: float = 0
    line: float = 0
    runner: float = 0
    limit: float = 0
    proposed: float = 0
    reserved: float = 0
    risk_sum: float = 0
    basis: float = 0
    entry: float = 0
    lots: float = 0
    units: float = 0
    before: float = 0
    shock: float = 0
    paid: float = 0
    end: int = 0
    exit: float = 0
    carry: float = 0
    gross: float = 0
    fees: float = 0

    def row(self):
        return {"add_" + k: v for k, v in asdict(self).items()}

    @property
    def cash(self):
        return self.gross - self.fees - self.carry


def allowance(c, leg, price, carry, share):
    # Test each stop at its own adverse execution price. Neither is a fill guarantee.
    d, e = c.d, c.h.e
    reserve = -0.5 * c.u * (shock(d, e, leg.line) + shock(d, e, leg.runner)) - carry
    cost = shock(d, price, leg.line)
    if not isfinite(cost + reserve) or min(reserve, cost, price) <= 0:
        return 0.0, reserve, cost
    cap = min(c.u, c.nominal / price, c.risk / cost, share * reserve / cost)
    return cap, reserve, cost


def amount(spec, units):
    step = Decimal(str(spec["lotSz"]))
    ct = float(spec["ctVal"])
    n = floor(units / (float(step) * ct) + 1e-10)
    lots = n * step
    if n < 1 or lots < Decimal(str(spec["minSz"])):
        return 0.0, 0.0
    return float(lots), float(lots) * ct


def proposal(c, spec, t, share):
    x = Ticket(signal=t, quote=c.h.last, line=c.halfstop, runner=c.h.stop)
    d = c.d
    x.limit = snap(x.quote * (1 + d * SLIP) ** 2, c.tick, d)
    capacity, _, _ = allowance(c, x, x.limit, c.carry, share)
    x.proposed, q = amount(spec, capacity)
    if q <= 0 or d * (c.h.first - x.limit) <= 0:
        return None
    x.status = "request"
    return x


def attempt(c, spec, x, t, row, rate, share):
    require(
        t == x.signal
        and not c.part
        and c.h.be
        and c.halfstop == x.line
        and c.h.stop == x.runner
    )
    if row is None or row[5] <= 0:
        return "no_trade"
    h, d = c.h, c.d
    o = row[1]
    if (
        d * (o - x.quote) > SLIP * x.quote + 1e-10
        or d * (o - x.line) <= 0
        or d * (o - h.e) < h.R
    ):
        return "open"
    entry = snap(o * (1 + d * SLIP), c.tick, d)
    if entry <= 0 or d * (entry - h.first) >= 0 or d * (entry - x.limit) > 1e-10:
        return "chase"
    x.paid = c.carry + d * c.u * rate * h.last
    cap, before, cost = allowance(c, x, entry, x.paid, share)
    lots, q = amount(spec, min(cap, x.proposed * float(spec["ctVal"])))
    if q <= 0:
        return "funding"
    x.before, x.shock = before, q * cost
    require(
        lots <= x.proposed
        and q <= c.u + 1e-9
        and q * entry <= c.nominal + 1e-8
        and x.shock <= min(c.risk, before * share) + 1e-8
    )
    x.lots, x.units, x.entry = lots, q, entry
    x.fees = q * entry * c.fee
    return "filled"


class Account(Journal):
    def step(self, t, data, indices, rates, last):
        pending = [h.leg for h in self.live.values() if h.leg.status == "request"]
        if pending:
            v = min(self.settled, self.equity, 500.0)
            reserved = sum(h.nominal for h in self.live.values()) + sum(
                h.c.nominal for h in self.live.values() if h.leg.status == "request"
            )
            budget = sum(h.risk for h in self.live.values())
            for x in pending:
                x.reserved, x.risk_sum, x.basis = reserved, budget, v
                if self.frozen:
                    x.status = "frozen"
                elif (
                    reserved > 0.90 * v
                    or budget > 0.0125 * v
                    or any(
                        h.risk > 0.0025 * v for h in self.live.values() if h.leg is x
                    )
                ):
                    x.status = "account"
        super().step(t, data, indices, rates, last)
