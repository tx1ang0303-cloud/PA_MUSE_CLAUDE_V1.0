"""Paper-only account allocator. No network, broker order types or side effects."""

from dataclasses import dataclass, replace
from decimal import Decimal
from threading import RLock

from safety import exposure, group, positive, valid_symbol
from structure import STEP, Plan

LIMIT = 5
VERSION = "room-v1"


def money(n):
    return Decimal(str(n))


@dataclass(frozen=True, slots=True)
class Scored(Plan):
    asof: int
    grade: int
    model: str


@dataclass(frozen=True, slots=True)
class SplitPlan(Plan):
    partial: float
    gate: bool = False


def version(plan):
    if type(plan) is SplitPlan:
        return "halves-floor-v1" if plan.gate else "halves-v1"
    return VERSION


def split_rooms(p, *, fee_bps=14):
    """Net R for each whole-unit target. Use the full adverse entry collar."""
    if type(fee_bps) is not int or fee_bps not in (7, 14, 19):
        raise ValueError("invalid comparison cost")
    if type(p) is not SplitPlan or type(p.gate) is not bool or not positive(p.partial):
        return None
    x, stop, a, b = map(money, (p.entry, p.stop, p.partial, p.target))
    d = p.side
    if d * (b - a) <= 0:
        return None
    fee = Decimal(fee_bps) / 10000
    cost_entry = x * (1 + d * Decimal("0.0005"))
    adverse = stop - d * Decimal("0.001") * x
    # The lot count was sized in the original 14bp R. Only reprice cash.
    risk = d * (x - adverse) + Decimal("0.0014") * (x + adverse)
    if min(cost_entry, adverse, risk) <= 0:
        return None
    return tuple(
        (d * (px - cost_entry) - fee * (px + cost_entry)) / risk for px in (a, b)
    )


def quality(plan):
    raw = room_quality(plan)
    if not raw or type(plan) is Plan:
        return raw
    if type(plan) is SplitPlan:
        room = split_rooms(plan)
        if not room or min(room) <= 0 or (plan.gate and room[0] < Decimal("0.5")):
            return 0
        return int(50 * sum(min(leg, Decimal(2)) for leg in room))
    if (
        type(plan) is not Scored
        or type(plan.grade) is not int
        or not 0 < plan.grade <= 200
        or plan.model not in ("staged", "swing")
        or type(plan.asof) is not int
        or (plan.asof + 28800 + 3 * 86400) % 604800 != 0
        or not plan.asof <= plan.end < plan.asof + 604800
    ):
        return 0
    return plan.grade


def comparable(a, b):
    return type(a) is type(b) and (
        type(a) is Plan
        or (type(a) is SplitPlan and a.gate == b.gate)
        or (type(a) is Scored and a.asof == b.asof and a.model == b.model)
    )


def room_quality(plan):
    """Cost-adjusted room at decision time. No fill or outcome information."""
    if (
        not isinstance(plan, Plan)
        or not valid_symbol(plan.symbol)
        or plan.market not in ("crypto", "stock")
        or type(plan.side) is not int
        or plan.side not in (-1, 1)
        or not all(positive(p) for p in (plan.stop, plan.entry, plan.target))
        or not isinstance(plan.key, str)
        or not plan.key.strip()
        or any(
            type(t) is not int or t <= 0 or t % STEP
            for t in (plan.end, plan.expiry, plan.known_at, plan.decision_time)
        )
        or plan.known_at > plan.end
        or plan.decision_time != plan.end
        or plan.expiry != plan.end + STEP
    ):
        return 0
    if plan.setup not in (
        ("H1", "H2", "range_failure")
        if plan.side == 1
        else ("L1", "L2", "range_failure")
    ):
        return 0
    if (
        plan.key
        != f"pa1/{plan.market}/{plan.symbol}/{plan.end}/{plan.setup}/{plan.side}"
    ):
        return 0
    if plan.market == "stock" and (
        type(plan.exit_by) is not int or plan.exit_by < plan.expiry
    ):
        return 0
    x, y, z = map(money, (plan.entry, plan.stop, plan.target))
    d = plan.side * (x - y)
    fee = Decimal("0.0014")
    if d <= 0 or plan.side * (z - x) <= 0:
        return 0
    room = (plan.side * (z - x) - fee * (x + z)) / (d + fee * (x + y))
    if room < 1:
        return 0
    # Cap the distant objective and discount cost-sensitive stops.
    return int(100 * min(room, Decimal(2)) / (1 + fee * (x + y) / d))


@dataclass(frozen=True)
class Request:
    plan: Plan
    risk: float
    margin: float
    eligible: bool = False
    checked_at: int = 0
    trigger_clear: bool = False


@dataclass(frozen=True)
class Slot:
    """One consolidated exposure per independent position or opening intent.
    Include the unfilled remainder in the same risk and margin after a partial fill.
    Protective orders must never be translated into opening intents.
    """

    key: str
    symbol: str
    owner: str
    state: str
    risk: float
    margin: float
    verified: bool
    filled: float = 0
    exchange_id: str = ""
    request: Request | None = None
    version: str = VERSION
    role: str = "open"


@dataclass(frozen=True)
class Snapshot:
    account: str
    seq: int
    now: int
    risk_cap: float
    margin_cap: float
    slots: tuple[Slot, ...]
    complete: bool = False
    locked: bool = True
    protection_ok: bool = False
    limit: int = LIMIT
    directions: tuple[tuple[int, str, int, int], ...] | None = None


@dataclass(frozen=True)
class Decision:
    action: str
    key: str = ""
    victim: str = ""


def directions_valid(s):
    if s.directions is None:
        return True
    if type(s.directions) is not tuple or not 1 <= len(s.directions) <= 6:
        return False
    keys = set()
    for rule in s.directions:
        if type(rule) is not tuple or len(rule) != 4:
            return False
        t, m, d, n = rule
        if (
            type(t) is not int
            or t % STEP
            or not t <= s.now < t + STEP
            or m not in ("stock", "crypto", "other")
            or type(d) is not int
            or d not in (-1, 1)
            or type(n) is not int
            or not 0 <= n <= LIMIT
            or (t, m, d) in keys
        ):
            return False
        keys.add((t, m, d))
    return True


def occupancy(rows, bucket):
    # Manual or incomplete metadata always consumes capacity conservatively.
    count = 0
    for a in rows:
        req = a.request
        if (
            a.owner != "system"
            or not isinstance(req, Request)
            or not isinstance(req.plan, Plan)
            or req.plan.symbol != a.symbol
            or req.plan.key != a.key
            or not quality(req.plan)
            or exposure(req.plan.market, req.plan.symbol, req.plan.side) == bucket
        ):
            count += 1
    return count


def direction_fits(s, p, rows):
    if s.directions is None:
        return True
    bucket = exposure(p.market, p.symbol, p.side)
    for t, m, d, n in s.directions:
        if t == p.end and (m, d) == bucket:
            return occupancy(rows, bucket) < n
    return False


def valid_book(s):
    if not (
        isinstance(s, Snapshot)
        and isinstance(s.account, str)
        and s.account.strip()
        and type(s.seq) is int
        and s.seq > 0
        and type(s.now) is int
        and s.now > 0
        and type(s.limit) is int
        and 1 <= s.limit <= LIMIT
        and positive(s.margin_cap)
        and positive(s.risk_cap)
        and type(s.slots) is tuple
        and len(s.slots) <= s.limit
        and s.complete is True
        and s.locked is False
        and s.protection_ok is True
        and directions_valid(s)
    ):
        return False
    keys = set()
    ids = set()
    for a in s.slots:
        if (
            not isinstance(a, Slot)
            or not isinstance(a.key, str)
            or not a.key.strip()
            or a.key in keys
            or not valid_symbol(a.symbol)
            or a.verified is not True
            or a.owner not in ("manual", "system", "external")
            or a.role != "open"
            or a.state not in ("position", "partial", "working", "reserved")
            or type(a.filled) not in (int, float)
            or not 0 <= a.filled <= 1e15
            or not positive(a.risk)
            or not positive(a.margin)
            or not isinstance(a.exchange_id, str)
            or a.exchange_id
            and a.exchange_id in ids
            or (a.state == "partial" and a.filled <= 0)
            or (a.state in ("working", "reserved") and a.filled != 0)
            or (a.state == "working" and not a.exchange_id.strip())
        ):
            return False
        keys.add(a.key)
        if a.exchange_id:
            ids.add(a.exchange_id)
    return sum(money(a.risk) for a in s.slots) <= money(s.risk_cap) and sum(
        money(a.margin) for a in s.slots
    ) <= money(s.margin_cap)


def allowed(s, x):
    return (
        isinstance(x, Request)
        and x.eligible is True
        and x.trigger_clear is True
        and type(x.checked_at) is int
        and x.checked_at == s.now
        and positive(x.risk)
        and positive(x.margin)
        and quality(x.plan) > 0
        and x.plan.end <= s.now < x.plan.expiry
    )


def fits(s, x, rows):
    return (
        len(rows) < s.limit
        and direction_fits(s, x.plan, rows)
        and all(group(row.symbol) != group(x.plan.symbol) for row in rows)
        and sum((money(a.risk) for a in rows), money(x.risk)) <= money(s.risk_cap)
        and sum((money(a.margin) for a in rows), money(x.margin)) <= money(s.margin_cap)
    )


def replaceable(s, a):
    x = a.request
    return (
        a.owner == "system"
        and a.state == "working"
        and a.verified is True
        and a.filled == 0
        and isinstance(x, Request)
        and isinstance(x.plan, Plan)
        and a.version == version(x.plan)
        and x.plan.key == a.key
        and x.plan.symbol == a.symbol
        and x.risk == a.risk
        and x.margin == a.margin
        and x.eligible is True
        and quality(x.plan) > 0
        and x.plan.end <= s.now < x.plan.expiry
    )


def weaker(s, x):
    return sorted(
        (
            a
            for a in reversed(s.slots)
            if replaceable(s, a)
            and comparable(x.plan, a.request.plan)
            and quality(x.plan) > quality(a.request.plan)
        ),
        key=lambda a: quality(a.request.plan),
    )


def propose(s, x, *, swap=True, budget=None):
    if not valid_book(s) or not allowed(s, x):
        return Decision("blocked")
    key = x.plan.key
    if any(a.key == key for a in s.slots):
        return Decision("duplicate", key)
    if fits(s, x, s.slots):
        return Decision("paper_reserve", key)
    if swap is True:
        for a in weaker(s, x):
            if type(x.plan) is SplitPlan and (x.risk > a.risk or x.margin > a.margin):
                continue
            if budget is not None and not budget(x, a):
                continue
            if fits(s, x, [r for r in s.slots if r.key != a.key]):
                return Decision("await_cancel", key, a.key)
    return Decision("hold", key)


@dataclass(frozen=True)
class Confirmation:
    account: str
    key: str
    exchange_id: str
    state: str
    cumulative: float
    verified: bool


class PaperQueue:
    """Single-process paper serialization. No exchange calls.
    Initialize only from an externally reconciled, complete account snapshot.
    The cancel phase retains the old slot, and freezes other decisions.
    """

    def __init__(self, snapshot):
        self._lock = RLock()
        self.snapshot = snapshot
        self.waiting = None
        self.seen = set()
        self.frozen = not valid_book(snapshot)

    def _reserve(self, x):
        p = x.plan
        row = Slot(
            p.key,
            p.symbol,
            "system",
            "reserved",
            x.risk,
            x.margin,
            True,
            request=x,
            version=version(p),
        )
        self.snapshot = replace(self.snapshot, slots=self.snapshot.slots + (row,))
        self.seen.add(p.key)
        return Decision("paper_reserve", p.key)

    def batch(self, requests):
        """Rank by ex ante quality and stop as soon as one cancellation is pending.
        Recheck any unprocessed requests on a new snapshot, never auto-retry.
        """
        with self._lock:
            if self.frozen or self.waiting is not None:
                return [Decision("blocked")]
            accepted = [x for x in requests if allowed(self.snapshot, x)]
            if any(not comparable(x.plan, accepted[0].plan) for x in accepted):
                return [Decision("blocked")]
            if len({x.plan.key for x in accepted}) != len(accepted):
                return [Decision("duplicate")]
            result = []
            for x in sorted(
                accepted, key=lambda a: (-quality(a.plan), a.plan.symbol, a.plan.key)
            ):
                d = self.submit(x)
                result.append(d)
                if d.action == "await_cancel":
                    break
            return result

    def preview(self, x, *, swap=True):
        return propose(self.snapshot, x, swap=swap)

    def submit(self, x, *, swap=True):
        with self._lock:
            if self.frozen or self.waiting is not None:
                return Decision("blocked")
            d = self.preview(x, swap=swap)
            if d.key and d.key in self.seen:
                return Decision("duplicate", d.key)
            if d.action == "paper_reserve":
                return self._reserve(x)
            if d.action == "await_cancel":
                victim = next(a for a in self.snapshot.slots if a.key == d.victim)
                self.waiting = (victim, x)
                self.seen.update((victim.key, d.key))
            return d

    def confirm(self, c, new, fresh):
        with self._lock:
            if self.frozen or self.waiting is None:
                return Decision("blocked")
            old, requested = self.waiting
            s = self.snapshot
            if not (
                isinstance(c, Confirmation)
                and c.verified is True
                and (c.account, c.key, c.exchange_id)
                == (s.account, old.key, old.exchange_id)
                and c.state == "cancelled"
                and type(c.cumulative) in (float, int)
                and c.cumulative == 0
                and valid_book(new)
                and new.account == s.account
                and new.seq > s.seq
                and new.now >= s.now
                and new.limit == s.limit
                and new.directions == s.directions
                and not any(
                    a.key == old.key or a.exchange_id == old.exchange_id
                    for a in new.slots
                )
                and all(
                    any(
                        a.key == b.key and a.symbol == b.symbol and a.owner == b.owner
                        for b in new.slots
                    )
                    for a in s.slots
                    if a.key != old.key
                )
            ):
                self.frozen = True
                return Decision("reconcile")
            self.waiting = None
            self.snapshot = new
            if (
                not isinstance(fresh, Request)
                or fresh.plan != requested.plan
                or propose(new, fresh, swap=False).action != "paper_reserve"
                or (
                    type(requested.plan) is SplitPlan
                    and (fresh.risk > requested.risk or fresh.margin > requested.margin)
                )
            ):
                return Decision("abandon")
            return self._reserve(fresh)
