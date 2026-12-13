"""PA67. Cash available at each decision. Offline only, same PA66 price paths."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from math import fsum, inf, isfinite
from pathlib import Path
from types import SimpleNamespace

from edge_budget import shock_rate
from proof66_entry import manifest as parent
from protect_study import cap_request
from quota_check import stress
from quota_stream import CASES, Balance, Tape, schedule
from recent_inputs import SHIFT
from runner_ledger import account
from verify_minute import require, same
from window_account import Exposure

RULES = ("realized", "bridge", "capped", "first", "full")
SWITCHES = ("steady", "adverse", "relief")


def manifest():
    parent()
    raw = (
        Path(__file__)
        .with_name("cash67_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "fac4ab5d4db0260e52377be373fe1afd9d6f0c39a518fde5b9a83a421bc85db4"
    )


def costs(case, switch, stamp):
    if (
        case not in CASES
        or switch not in SWITCHES
        or type(stamp) is not int
        or stamp <= 0
    ):
        raise ValueError("invalid case")
    if switch == "steady" or stamp < SHIFT:
        return case
    return (19, 5) if switch == "adverse" else (7, 0)


class Charges:
    """Entry-cohort costs for counterfactual settlements. Never passed to allocation."""

    def __init__(self, db, book, case, switch):
        self.db, self.book = db, book
        self.tape, self.bank = book.tape, book.bank
        self.case, self.switch = case, switch

    def quote(self, arm, k, q, fee, extra):
        require((fee, extra) == self.case)
        pair = costs(self.case, self.switch, self.db.plans[k].end)
        return self.book.quote(arm, k, q, *pair)


@dataclass(frozen=True)
class Unsold:
    key: str
    side: int
    entry: float
    target: float
    units: float
    risk: float

    def __post_init__(self):
        if (
            not self.key
            or type(self.side) is not int
            or self.side not in (-1, 1)
            or not all(
                isfinite(v) and v > 0
                for v in (self.entry, self.target, self.units, self.risk)
            )
            or self.side * (self.target - self.entry) <= 0
        ):
            raise ValueError("invalid open exposure")


class Clock(Tape):
    def __init__(self, db, book):
        super().__init__(db, book)
        self.updates = {}
        self.unsold = {}

    def issue(self, x, q, risk, margin):
        p = x.request.plan
        k = p.key
        z = self.db.pending[k]
        require(x.owner == "system" and self.clock == p.end and k not in self.live)
        end, hit = z.release, 0
        if z.reason == "trigger" and k in self.book.bank["halves"]:
            e = self.book.bank["halves"][k]
            end, hit = e["exit_end"], e["entry_time"]
            require(self.clock <= hit == z.hit and hit + 60 == z.release <= end)
            self.fills[k] = q
            c = self.book.case
            for t, _, v in self.book.quote("halves", k, q, *c).cash:
                require(self.clock < t <= end)
                self.events[t][c].append(v)
            # Populate the separate evidence stream only when fills become observable.
            face = float(self.book.tape.meta[p.symbol]["ctVal"])
            first = e["first"] or e["trim"]
            self.updates.setdefault(hit + 60, []).append(
                (
                    k,
                    Unsold(
                        k,
                        p.side,
                        e["entry"],
                        p.partial,
                        q * face,
                        stress(p, self.book.tape.meta[p.symbol], q),
                    ),
                )
            )
            self.updates.setdefault(first + 60 if first else end, []).append((k, None))
        self.live[k] = Exposure(x, end, hit, 0.0, risk, margin)

    def step(self, t, ledger):
        held = self.advance(t, {self.book.case: ledger})
        for u in sorted(x for x in self.updates if x <= t):
            for k, v in self.updates.pop(u):
                if v is None:
                    del self.unsold[k]
                else:
                    self.unsold[k] = v
        require(self.unsold.keys() <= {z.key for z in held if z.state == "position"})
        return held, list(self.unsold.values())


def future_cap(cash, peak, used, live):
    """Negative revisions never credit unreceived money to the risk budget."""
    if (
        not all(isfinite(x) for x in (cash, peak, used))
        or cash <= 0
        or peak < max(500.0, cash)
        or used < 0
        or len(live) != len({p.key for p in live})
        or fsum(p.risk for p in live) > used + 1e-8
    ):
        raise ValueError("inconsistent live snapshot")
    bound = inf
    if peak <= 500:
        for z in live:
            receipt = (
                0.5 * z.units * (z.side * (z.target - z.entry) - 0.0019 * z.target)
            )
            proposed = cash - 500 + receipt
            if not isfinite(proposed):
                raise ValueError("non-finite projection")
            if proposed > 0:
                others = max(0.0, used - z.risk)
                bound = min(bound, max(0.0, proposed / 2 - others))
    return bound


def room(p, spec, qty, cash):
    """Conditional capacity after TP1 or both targets, before any unobserved funding."""
    if (
        not all(
            not isinstance(x, bool) and isfinite(x) and x > 0
            for x in (qty, cash, p.entry, p.partial, p.target, float(spec["ctVal"]))
        )
        or type(p.side) is not int
        or p.side not in (-1, 1)
        or not p.side * p.entry < p.side * p.partial < p.side * p.target
    ):
        raise ValueError("bad proposal")
    d = p.side
    units = float(spec["ctVal"]) * qty
    e = p.entry * (1 + d * 0.0005)
    a, b = [units / 2 * (d * (px - e) - 0.0019 * px) for px in (p.partial, p.target)]
    first = cash - 500 - 0.0019 * e * units + a
    if not isfinite(first) or not isfinite(first + b):
        raise ValueError("non-finite target")
    return first / 2, (first + b) / 2


def decide(t, part, held, live, meta, guards, caps, balance, rule, prior):
    """Receives only settled cash, current proposals and observed exposure."""
    if (
        rule not in RULES
        or (rule == "capped") != (prior is not None)
        or any(z.owner != "system" or not z.request for z in held)
    ):
        raise ValueError("invalid rule or existing position")
    if any(x.key not in {h.key for h in held if h.state == "position"} for x in live):
        raise ValueError("unobserved position")
    used = fsum(shock_rate(x.request.plan, 0.02) * x.margin for x in held)
    prospective = (
        future_cap(balance.cash, balance.high, used, live)
        if rule != "realized"
        else inf
    )
    slots = max(1, min(5 - len(held), len(part)))
    limits = {}
    for p in part:
        ceiling = (
            caps[p.key]
            if prior is None
            else cap_request(p, caps[p.key], prior.get(p.key))
        )
        limits[p.key] = min(ceiling, prospective / slots / shock_rate(p, 0.02))
    # PA66 allocator expects a map. Every reference here is the same known snapshot.
    selected, sizes, trace = schedule(
        t,
        part,
        held,
        meta,
        guards,
        limits,
        dict.fromkeys(CASES, balance),
        "reserve",
        band=True,
    )
    reject = set()
    bykey = {p.key: p for p in part}
    for r in trace:
        k = r["key"]
        q = r["qty"]
        first = full = None
        if q:
            first, full = room(bykey[k], meta[bykey[k].symbol], q, balance.cash)
            if (
                rule in ("first", "full")
                and balance.high <= 500
                and (first if rule == "first" else full) < r["pair_risk"]
            ):
                reject.add(k)
                r.update(why="target_space", qty=0.0, risk=0.0)
        elif prior is not None and k not in prior:
            r["why"] = "no_parent"
        elif (
            isfinite(prospective)
            and prospective / slots + 1e-10 < r["pair_risk"] <= r["each"] + 1e-10
        ):
            r["why"] = "overlap"
        r.update(
            bridge=prospective if isfinite(prospective) else None,
            proposed=q,
            first_space=first,
            full_space=full,
            unsold=len(live),
        )
    require(fsum(r["risk"] for r in trace) <= prospective + 1e-8)
    return [x for x in selected if x.key not in reject], sizes, trace


def serial_filter(chosen, trace, held, high):
    """Additional diagnostic after a same-batch conflict. Keep the allocator's first choice."""
    if high > 500:
        return chosen
    keep = chosen[:0] if held else chosen[:1]
    drop = {x.key for x in chosen} - {x.key for x in keep}
    for r in trace:
        if r["key"] in drop:
            r.update(why="serial", qty=0.0, risk=0.0)
    return keep


def simulate(db, book, seq, t, case, rule, prior=None, switch="steady", serial=False):
    if type(serial) is not bool:
        raise ValueError("invalid serial mode")
    if rule not in RULES or (prior is not None) != (rule == "capped"):
        raise ValueError("invalid admission")
    costs(case, switch, t)
    fees = Charges(db, book, case, switch)
    engine = Clock(db, fees)
    balance = Balance()
    accepted = {}
    rows = []
    for stamp, items in groupby(seq, key=lambda p: p.end):
        require(stamp >= t)
        block = list(items)
        held, live = engine.step(stamp, balance)
        chosen, sizes, trace = decide(
            stamp,
            block,
            held,
            live,
            book.tape.meta,
            db.guards,
            db.caps,
            balance,
            rule,
            prior,
        )
        if serial:
            chosen = serial_filter(chosen, trace, held, balance.high)
        rows.extend(trace)
        for x in chosen:
            k = x.request.plan.key
            require(k not in accepted and k == x.key)
            q, risk, amount = sizes[k]
            if prior is not None:
                require(
                    stamp == prior[k][0] and amount <= prior[k][1] and q <= prior[k][2]
                )
            accepted[k] = (stamp, amount, q)
            engine.issue(x, q, risk, amount)
    engine.step(max([t, engine.clock, *engine.events, *engine.updates]) + 60, balance)
    require(not engine.events and not engine.updates and not engine.unsold)
    admitted = [p for p in seq if p.key in accepted]
    result = account(db, fees, admitted, "halves", *case, t, "first_gain", accepted)
    require(
        result.bids == accepted
        and engine.fills == {k: x["qty"] for k, x in result.tx.items()}
    )
    same(500 + result.v["net"], balance.cash)
    return result, SimpleNamespace(
        rows=rows, bids=accepted, fills=engine.fills, balance=balance
    )
