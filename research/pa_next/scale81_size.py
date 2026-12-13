"""Reserve a single add inside the original ticket, using paid-out proceeds."""

import hashlib
from dataclasses import dataclass
from decimal import Decimal
from math import floor
from pathlib import Path

from retain76_trade import Policy
from retain76_trade import check as prev
from trend70_signals import snap
from verify_minute import require
from wave71_book import Book

ARMS = ("guard", "one", "two_fast", "two_resume", "one_fast", "one_resume")
FEE = 0.0019
SLIP = 0.0005


def check():
    prev()
    p = Path(__file__).with_name("scale81_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "5111a4fb810bb10d6eecb6776741957a31b85f17278f169da7b502a087f34114"
    )


@dataclass(frozen=True)
class Plan(Policy):
    policy: str = "guard"
    choice: str = "guard"

    def __post_init__(self):
        super().__post_init__()
        require(self.choice in ARMS and self.policy == "guard")


@dataclass
class Ticket:
    signal: int = 0
    status: str = "none"
    line: float = 0.0
    quote: float = 0.0
    limit: float = 0.0
    lots: float = 0.0
    units: float = 0.0
    bank: float = 0.0
    budget: float = 0.0
    shocked: float = 0.0
    residual: float = 0.0
    base: float = 0.0
    exposure: float = 0.0
    reserved: float = 0.0
    opened: int = 0
    price: float = 0.0
    exited: int = 0
    out: float = 0.0
    why: str = ""
    carry: float = 0.0
    actual_bank: float = 0.0
    adverse: float = 0.0
    exposure_used: float = 0.0


def shock(d, entry, stop):
    exit_price = (stop - d * 0.02 * entry) * (1 - d * SLIP)
    if exit_price <= 0:
        return float("inf")
    return d * (entry - exit_price) + FEE * (entry + exit_price) + 0.001 * entry


def stress(c, price, qty, paid, carry, line):
    d = c.d
    bank = c.u * ((d * (paid - c.e) - FEE * paid) * 0.5 - FEE * c.e) - carry
    # Original open fee already charged to the bank. No double charge on runner.
    cost = shock(d, c.e, c.stop) - FEE * c.e
    residual = bank - 0.5 * c.u * cost
    risk = qty * shock(d, price, line)
    return bank, residual, risk


def permitted(c, x, price, qty, paid, carry):
    bank, residual, risk = stress(c, price, qty, paid, carry, x.line)
    used = price * qty + 0.5 * c.e * c.u
    if (
        bank <= 0
        or risk > min(c.risk, bank * 0.5) + 1e-10
        or residual - risk < bank * 0.5 - 1e-10
    ):
        return "shock"
    if used > c.nominal + 1e-10:
        return "notional"
    return ""


def propose(c, info, paid, now, line, carry):
    d = c.d
    x = Ticket(signal=now, line=line, quote=c.last, status="proposed")
    worst = snap(c.last * (1 + d * SLIP) ** 2, c.tick, d)
    x.limit = worst
    bank, residual, cost = stress(c, worst, 1.0, paid, carry, line)
    x.bank = bank
    if not (
        bank > 0
        and residual > bank * 0.5
        and cost > 0
        and cost < float("inf")
        and worst > 0
        and line > 0
    ):
        x.status = "buffer"
        return x
    ct = float(info["ctVal"])
    step = Decimal(str(info["lotSz"]))
    amount = min(
        c.u * 0.5,
        (c.nominal - 0.5 * c.e * c.u) / worst,
        min(c.risk, bank * 0.5, residual - bank * 0.5) / cost,
    )
    lots = floor(amount / (ct * float(step)) + 1e-10) * step
    if lots < Decimal(str(info["minSz"])):
        x.status = "minimum"
        return x
    x.lots = float(lots)
    x.units = x.lots * ct
    x.budget = bank * 0.5
    x.shocked = cost * x.units
    x.residual = residual - x.shocked
    require(
        x.units <= 0.5 * c.u + 1e-10
        and not permitted(c, x, worst, x.units, paid, carry)
    )
    return x


class Portfolio(Book):
    def step(self, t, data, indices, rates, last):
        # Use a single snapshot BEFORE any of this execution interval's fills.
        estimates = None
        for h in self.live.values():
            if not h.info:
                h.info = self.specs[h.p.s]
            if h.ticket.status != "proposed":
                continue
            if estimates is None:
                estimates = (
                    min(self.equity, self.settled, 500.0),
                    sum(v.nominal for v in self.live.values()),
                    sum(v.risk for v in self.live.values()),
                    self.frozen,
                )
            h.snapshot = estimates
        super().step(t, data, indices, rates, last)
