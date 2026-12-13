"""Five confirmed alternating swing points and 4h break or retest entries."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from channel82_signal import tag
from early83_signal import convert
from failure85_signal import Signal
from prepare import aggregate
from swing87_engine import check as old
from swing87_engine import execute
from trend70_signals import snap
from value75_signals import build, reward
from verify_minute import require
from wave71_rank import FOUR, daily, midnight

ARMS = (
    "guard",
    "clock",
    "range",
    "loose",
    "coil",
    "leader",
    "room",
    "test",
    "pull",
    "select",
    "mix",
    "plus",
)


def check():
    old()
    b = Path(__file__).with_name("triangle88_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(b.encode()).hexdigest()
        == "66b784bd56e684d8e7fade1f08c1636181c691a44fc276e80ddd840535faa372"
    )


def tips(h, l):
    chain = []
    for i in range(1, len(h) - 1):
        high = h[i] > max(h[i - 1], h[i + 1])
        low = l[i] < min(l[i - 1], l[i + 1])
        if high and low:
            chain.clear()
            continue
        if not high and not low:
            continue
        sign = 1 if high else -1
        v = h[i] if high else l[i]
        if chain and chain[-1][0] == sign:
            if sign * (v - chain[-1][2]) < 0:
                continue
            chain.pop()
        chain.append((sign, i, float(v)))
    return chain[-5:] if len(chain) >= 5 else []


def bullish(r, d):
    return d * (r[4] - r[1]) > 0 and d * (2 * r[4] - r[2] - r[3]) >= -1e-12 * abs(r[4])


@dataclass(frozen=True)
class Shape:
    upper: float
    lower: float
    width: float
    narrow: bool
    turns: tuple
    bottom: float


def recognize(x, d):
    require(len(x) == 19 and d in (1, -1))
    if not bullish(x[-1], d):
        return None
    h = d * x[:, 2 if d == 1 else 3]
    l = d * x[:, 3 if d == 1 else 2]
    z = tips(h[:-1], l[:-1])
    if not z:
        return None
    a = [v for v in z if v[0] > 0]
    b = [v for v in z if v[0] < 0]
    highs = [v[2] for v in a]
    lows = [v[2] for v in b]
    level = highs[-1]
    floor = lows[-1]
    if min(highs) <= max(lows) or l[-1] <= floor or d * x[-1, 4] <= level:
        return None
    if np.max(d * x[a[-1][1] : -1, 4]) > level:
        return None
    tight = bool(
        level <= highs[0] and floor >= lows[0] and (level < highs[0] or floor > lows[0])
    )
    return Shape(
        level,
        floor,
        max(highs) - min(lows),
        tight,
        tuple(i for _, i, _ in z),
        float(min(l[b[-1][1] :])),
    )


def retest(x, d, p):
    touch = False
    for i, r in enumerate(x):
        low = d * r[3 if d == 1 else 2]
        if low <= p.lower or d * r[4] < p.upper:
            return None
        touch = touch or low <= p.upper
        if touch and d * r[4] > p.upper and bullish(r, d):
            return i + 1
    return None


@dataclass(frozen=True)
class Idea(Signal):
    narrow: bool = False
    netroom: float = 0.0
    span: float = 0.0
    pivot: str = ""

    @property
    def ttl(self):
        return 2 * FOUR

    def allows(self, arm):
        require(arm in ARMS)
        if self.source == "parent":
            return arm in ("guard", "clock", "mix", "plus")
        if self.source == "break":
            return (
                arm == "range"
                or (arm == "loose" and not self.narrow)
                or (
                    self.narrow
                    and (
                        arm == "coil"
                        or arm == "leader"
                        and self.rank <= self.count // 4
                        or arm == "room"
                        and self.netroom >= 1
                    )
                )
            )
        require(self.source == "retest")
        return arm == "test" or (
            self.narrow
            and (
                arm in ("pull", "mix")
                or arm in ("select", "plus")
                and self.rank <= self.count // 4
                and self.netroom >= 1
            )
        )


def create(s, spec, d, x, dt, info, pat, wait):
    mom, rank, liq, n = info
    if rank > n // 2 or mom * d <= 0:
        return None
    up, dn = (2, 3) if d == 1 else (3, 2)
    tick = float(spec["tickSz"])
    t = dt + wait * FOUR
    r = x[18 + wait]
    bottom = min(pat.bottom, float(min(d * x[18 : 19 + wait, dn])))
    entry = round(snap(r[up], tick, d) + d * tick, 12)
    stop = round(snap(d * bottom, tick, -d) - d * tick, 12)
    if min(entry, stop) <= 0 or d * (entry - stop) < 0.012 * entry:
        return None
    loc = (r[4] - r[dn]) / (r[up] - r[dn])
    unit, loss = reward(entry, stop, d * (pat.upper + pat.width), d)
    require(loss > 0)
    return Idea(
        s,
        spec["market"],
        d,
        "TR" if wait else "TB",
        rank,
        midnight(t),
        t,
        entry,
        stop,
        round((n - rank) / (n - 1) + abs(mom) + loc, 10),
        mom,
        liq,
        n,
        d * pat.upper,
        3,
        4,
        stop,
        stop,
        False,
        False,
        False,
        dt,
        "retest" if wait else "break",
        pat.narrow,
        float(unit / loss),
        pat.width,
        ",".join(str(i) for i in pat.turns),
    )


def scan(s, spec, a, eligible, lo, hi):
    for raw in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
        start = np.flatnonzero(raw[:, 0] % FOUR == 0)
        if not len(start):
            continue
        z = raw[start[0] :]
        n = len(z) // 16
        if n < 19:
            continue
        b = z[: 16 * n].reshape(n, 16, 6)
        x = aggregate(b)
        valid = b[:, -1, 5] > 0
        for j in range(18, n):
            dt = int(x[j, 0]) + FOUR
            if dt < lo - 2 * FOUR or dt >= hi:
                continue
            info = eligible.get((s, midnight(dt)))
            if not info or info[1] > info[3] // 2 or not valid[j - 18 : j + 1].all():
                continue
            d = 1 if info[0] > 0 else -1
            segment = x[j - 18 : j + 1]
            pat = recognize(segment, d)
            if not pat:
                continue
            if dt >= lo:
                p = create(s, spec, d, segment, dt, info, pat, 0)
                if p:
                    yield p
            wait = retest(x[j + 1 : j + 3], d, pat)
            if not wait or not valid[j + 1 : j + wait + 1].all():
                continue
            now = dt + wait * FOUR
            if not lo <= now < hi:
                continue
            at = eligible.get((s, midnight(now)))
            if at:
                p = create(s, spec, d, x[j - 18 : j + 1 + wait], dt, at, pat, wait)
                if p:
                    yield p


def generate(data, specs, ranks, lo, hi):
    check()
    parents = [
        p for p in build(data, specs, ranks, lo, hi) if p.pushes >= 2 and lo <= p.t < hi
    ]
    flags = tag(parents, data)
    ideas = [
        Idea(
            **asdict(convert(p, not flags[p.s, p.t].admit("protect"))),
            origin=p.t,
            source="parent",
        )
        for p in parents
    ]
    eligible = daily(data, specs, ranks)
    for s, (a, _) in data.items():
        ideas.extend(scan(s, specs[s], a, eligible, lo, hi))
    return sorted(
        ideas, key=lambda p: (p.t, p.s, p.source != "parent", -p.score, p.origin)
    )


def choose(ideas, arm):
    seen = set()
    selected = []
    for p in ideas:
        key = (p.s, p.drive)
        if key in seen or not p.allows(arm):
            continue
        seen.add(key)
        selected.append(p)
    return sorted(selected, key=lambda p: (p.t, -p.score, p.s))


def split(ideas):
    return {a: choose(ideas, a) for a in ARMS}


def booked(plans, data, specs, rates, lo, hi, kw):
    for arm in ARMS:
        yield (
            arm,
            execute(
                plans[arm],
                "guard" if arm == "guard" else "clock",
                data,
                specs,
                rates,
                lo,
                hi,
                kw,
            ),
        )
