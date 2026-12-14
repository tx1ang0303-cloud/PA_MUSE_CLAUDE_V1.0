"""Only completed bars may create or price an order. No real trading integration."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

from boost92_size import check as previous
from swing87_engine import Journal
from tranche90_extra import Protected
from trend70_signals import snap
from triangle88_signal import Idea
from verify_minute import require
from wave71_rank import FOUR

EXTRA = ("after", "firm")
LIMITS = ("level", "prior", "halfway", *EXTRA)
ARMS = ("bank", "subset", *LIMITS[:3], "reclaim", *EXTRA)


def check():
    previous()
    b = Path(__file__).with_name("edge93_followup.txt").read_text(encoding="utf8")
    require(
        sha256(b.encode()).hexdigest()
        == "e682c1ed09c498301527cc938cceac2b115bed4d31c7491631281a9cc2504c3a"
    )
    protocol = (
        Path(__file__).with_name("edge93_protocol.txt").read_text(encoding="utf8")
    )
    require(
        sha256(protocol.encode()).hexdigest()
        == "50f04bf8d936335a7390c5fdbcf14a51ea17a62dbab6cd440a6546b4c80436a7"
    )


@dataclass(frozen=True)
class Entry(Idea):
    method: str = ""
    initial: int = 0
    listed: int = 0
    first_price: float = 0.0
    before: float = 0.0
    settle: float = 0.0

    @property
    def ttl(self):
        return self.initial + 2 * FOUR - self.t


def draft(p, a):
    idx = int(a[:, 0].searchsorted(p.t))
    j = int(a[:, 0].searchsorted(p.origin - FOUR))
    left = a[j - 16 : j]
    final = a[idx - 16 : idx]
    final = final[final[:, 5] > 0]
    require(
        len(final)
        and a[idx - 1, 0] == p.t - 900
        and len(left) == 16
        and left[0, 0] == p.origin - 2 * FOUR
        and left[-1, 0] == p.origin - FOUR - 900
    )
    d = p.side
    v = left[left[:, 5] > 0]
    before = d * max(d * v[:, 2 if d > 0 else 3]) if len(v) else 0.0
    return Entry(
        **asdict(p),
        initial=p.t,
        listed=p.t,
        first_price=p.entry,
        before=float(before),
        settle=float(final[-1, 4]),
    )


def reclaim(p, a, tick, hi):
    d = p.side
    i = a[:, 0].searchsorted(p.initial)
    touch = False
    for j, r in enumerate(a[i : i + 31]):
        t = p.initial + (j + 1) * 900
        if t >= hi or r[0] != t - 900 or r[5] <= 0:
            return None
        low = d * r[3 if d > 0 else 2]
        high = d * r[2 if d > 0 else 3]
        if low <= d * p.stop:
            return None
        touch = touch or low <= d * p.level
        c = d * r[4]
        if not (touch and c > max(d * p.level, d * r[1]) and 2 * c >= high + low):
            continue
        price = round(snap(d * high, tick, d) + d * tick, 12)
        if (
            price <= 0
            or d * (price - p.entry) > 1e-10
            or d * (price - p.stop) < 0.012 * price
        ):
            return None
        return replace(p, t=t, listed=t, method="reclaim", flag=False, entry=price)
    return None


def propose(p, a, tick, hi, arm):
    require(arm in ARMS and p.initial == p.t)
    if arm == "bank":
        return replace(p, method=arm)
    if arm == "reclaim":
        return reclaim(p, a, tick, hi)
    if arm in EXTRA:
        x = propose(p, a, tick, hi, "level")
        if x is None:
            return None
        d = p.side
        idx = a[:, 0].searchsorted(p.t)
        for i, r in enumerate(a[idx : idx + 31]):
            now = p.t + 900 * (i + 1)
            if (
                now >= hi
                or r[0] != now - 900
                or r[5] <= 0
                or d * (r[3 if d == 1 else 2] - p.stop) <= 0
            ):
                return None
            if d * (r[2 if d == 1 else 3] - p.entry) >= 0:
                if d * (r[4] - (p.level if arm == "after" else p.entry)) <= 0:
                    return None
                return replace(x, t=now, listed=now, method=arm)
        return None
    quote = {
        "level": p.level,
        "subset": p.level,
        "prior": p.before,
        "halfway": 0.5 * (p.settle + p.level),
    }[arm]
    d = p.side
    price = snap(quote, tick, -d)
    if (
        price <= 0
        or d * (p.entry - price) <= 0
        or d * (p.settle - price) <= 0
        or d * (price - p.stop) < 0.012 * price
    ):
        return None
    if arm == "subset":
        return replace(p, method=arm)
    return replace(p, method=arm, entry=price, flag=False)


def delayed(p, a, hi):
    at = p.t + 900
    if at >= hi or at >= p.initial + 2 * FOUR:
        return None
    i = a[:, 0].searchsorted(p.t)
    if i >= len(a) or a[i, 0] != p.t:
        return None
    r = a[i]
    d = p.side
    low = d * r[3 if d > 0 else 2]
    high = d * r[2 if d > 0 else 3]
    missed = low <= d * p.entry if p.method in LIMITS else high >= d * p.entry
    if r[5] > 0 and (missed or low <= d * p.stop):
        return None
    return replace(p, t=at)


def choose(ideas, raw, specs, hi, arm):
    unique = {}
    for p in ideas:
        item = propose(p, raw[p.s][0], float(specs[p.s]["tickSz"]), hi, arm)
        if item is None:
            continue
        key = (item.s, item.t)
        if key not in unique or item.score > unique[key].score:
            unique[key] = item
    return sorted(unique.values(), key=lambda p: (p.t, -p.score, p.s))


class Account(Journal):
    def expire(self, t):
        for s, h in list(self.live.items()):
            if not h.start and t >= h.p.initial + 2 * FOUR:
                self.cancel(s, t, "expiry")


class Trade(Protected):
    def __init__(self, p, rule, tick, sizing, *, specs):
        super().__init__(
            p, rule, tick, sizing, kind="brake_bank", specs=specs, levels=None
        )
        if p.method in LIMITS:
            require(not p.flag and self.h.phase == "direct" and p.t > 0)
            self.h.phase = "limit"
            self.h.confirmed = p.t

    def ledger(self):
        d = super().ledger()
        p = self.p
        require(p.listed <= p.t <= self.start < p.initial + 2 * FOUR)
        return dict(
            **d,
            initial=p.initial,
            listed=p.listed,
            original=p.first_price,
            level=p.level,
            prior=p.before,
            signal_close=p.settle,
            intrabar=int(self.h.intrabar),
        )
