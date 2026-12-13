"""Offline marginal exposure tests, never alter existing positions."""

import hashlib
import json
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np

from failure85_signal import Position
from swing87_engine import policy
from trend70_account import size
from trend70_data import date
from triangle88_extra import check as previous
from triangle88_extra import split
from verify_minute import require
from wave71_book import Book, run
from wave71_rank import midnight

CONTROL = ("guard", "clock", "divide", "confirm")
ARMS = (
    *CONTROL,
    "alone",
    "pair",
    "batch",
    "side",
    "protected",
    "half",
    "ladder",
    "loss",
    "together",
    "clock_pair",
    "confirm_pair",
)


def source(arm):
    require(arm in ARMS)
    return (
        arm
        if arm in CONTROL
        else arm.split("_")[0]
        if arm.endswith("_pair")
        else "divide"
    )


def check():
    previous()
    x = Path(__file__).with_name("cluster89_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(x.encode()).hexdigest()
        == "af351d8506e77c7b7347febc1a6ce4d351d98624f7467dab2da5d68bb667faea"
    )


def returns(a, t):
    a = a[: a[:, 0].searchsorted(t)]
    if not len(a):
        return np.full(168, np.nan)
    wanted = t - 900 - np.arange(168, -1, -1) * 3600
    i = a[:, 0].searchsorted(wanted)
    v = a[np.minimum(i, len(a) - 1)]
    ok = (v[:, 0] == wanted) & (v[:, 5] > 0) & (v[:, 4] > 0)
    valid = ok[1:] & ok[:-1] & (np.diff(i) == 4)
    out = np.full(168, np.nan)
    out[valid] = v[1:, 4][valid] / v[:-1, 4][valid] - 1
    return out


def pearson(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 48:
        return n, None
    x = x[ok]
    y = y[ok]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return n, None
    a = x - x.mean()
    b = y - y.mean()
    return n, float(a @ b) / sqrt(float(a @ a) * float(b @ b))


class Links:
    def __init__(self, data):
        self.data = data
        self.vec = {}
        self.cache = {}

    def get(self, s, t):
        if (s, t) not in self.vec:
            self.vec[s, t] = returns(self.data[s][0], t)
        return self.vec[s, t]

    def compare(self, p, q):
        i, j = sorted((p.s, q.s))
        k = (i, j, p.t)
        if k not in self.cache:
            self.cache[k] = pearson(self.get(i, p.t), self.get(j, p.t))
        n, r = self.cache[k]
        return n, None if r is None else r * p.side * q.side


def allowance(strategy, linked):
    if strategy == "ladder":
        return 1 / (1 + linked)
    if strategy == "half" and linked:
        return 0.5
    return 1.0


def gate(strategy, state, seed):
    if strategy in ("pair", "clock_pair", "confirm_pair"):
        return sum(r["link"] for r in state) <= 1
    if strategy == "protected":
        return sum(r["link"] and not r["locked"] for r in state) <= 1
    if strategy == "alone":
        return not any(r["link"] for r in state)
    if strategy == "side":
        return sum(r["side"] for r in state) <= 1
    if strategy == "batch":
        return sum(r["batch"] for r in state) <= 1
    if strategy == "loss":
        return not any(r["link"] and r["red"] for r in state)
    if strategy == "together":
        return seed or any(r["link"] for r in state)
    require(strategy in (*CONTROL, "half", "ladder"))
    return True


def choose(p, state, arm, seed, replace):
    same = state.get(p.s)
    if same and same["filled"]:
        return "held", None
    if same:
        choices = [p.s]
    else:
        if len(state) < 5 and gate(arm, state.values(), seed):
            return "try", None
        choices = sorted(
            (s for s, r in state.items() if not r["filled"]),
            key=lambda s: (state[s]["score"], s),
        )
        if not choices and len(state) == 5:
            return "full", None
    for s in choices:
        if not gate(arm, [r for k, r in state.items() if k != s], seed):
            continue
        if not replace or state[s]["score"] >= p.score:
            return "priority", None
        return "try", s
    return "overlap", None


class Cluster(Book):
    def __init__(self, *args, arm, links, counts, detail=True, **kw):
        super().__init__(*args, **kw)
        self.arm = arm
        self.links = links
        self.counts = counts
        self.detail = detail
        self.decisions = []
        self.maxrisk = 0.0
        self.maxlinked = 0.0
        self.missing = 0
        self.scaled = 0

    def exposure(self, p, h):
        q = h.p
        n, r = (0, None) if q.s == p.s else self.links.compare(p, q)
        common = p.m == q.m
        planned = (
            h.pnl(h.stop * (1 - h.d * self.rule.slip / 10000)) if h.start else None
        )
        return {
            "t": q.t,
            "score": q.score,
            "filled": bool(h.start),
            "n": n,
            "rho": r,
            "link": bool(p.s != q.s and (common if r is None else r >= 0.70)),
            "side": bool(common and p.side == q.side),
            "batch": bool(common and p.t == q.t),
            "locked": bool(h.be and not h.due and planned >= 0),
            "red": bool(h.start and h.mark < 0),
            "risk": h.risk,
            "mark": h.mark,
            "stop": h.stop,
            "nominal": h.nominal,
            "planned": planned,
            "be": h.be,
            "due": h.due,
        }

    def admit(self, p):
        state = {s: self.exposure(p, h) for s, h in self.live.items()}
        seed = self.counts[p.t, p.m] > 1
        stamp = p.t + self.rule.delay
        base = min(self.equity, self.settled, 500.0)
        result, old = (
            ("paused", None)
            if self.frozen
            else choose(p, state, self.arm, seed, self.rule.replace)
        )
        peers = [r for s, r in state.items() if s != old and s != p.s]
        linked = sum(r["link"] for r in peers)
        unknown = sum(r["rho"] is None for r in peers)
        self.missing += unknown
        factor = allowance(self.arm, linked)
        if result == "try":
            reserve = sum(h.risk for s, h in self.live.items() if old != s)
            nominal = sum(h.nominal for s, h in self.live.items() if old != s)
            restricted = (
                reserve
                if factor == 1
                else max(reserve, base * (0.0125 - 0.0025 * factor))
            )
            info = self.specs[p.s]
            sizing = size(p, info, base, nominal, restricted)
            if sizing is None:
                result = "budget"
            else:
                if old:
                    self.cancel(old, stamp, "replace")
                h = self.trade_type(p, self.rule, float(info["tickSz"]), sizing)
                self.live[p.s] = h
                require(
                    len(self.live) <= 5
                    and h.risk <= 0.0025 * factor * base + 1e-8
                    and reserve + h.risk <= 0.0125 * base + 1e-8
                    and nominal + h.nominal <= 0.9 * base + 1e-8
                )
                self.maxslots = max(self.maxslots, len(self.live))
                self.maxrisk = max(self.maxrisk, reserve + h.risk)
                self.maxlinked = max(
                    self.maxlinked, h.risk + sum(r["risk"] for r in peers if r["link"])
                )
                self.scaled += factor < 1
                self.log.append(
                    {
                        "t": stamp,
                        "s": p.s,
                        "decision": p.t,
                        "action": "pending",
                        "score": p.score,
                        "slots": len(self.live),
                        "base": base,
                        "reserve": reserve + h.risk,
                        "nominal": nominal + h.nominal,
                        "risk": h.risk,
                    }
                )
                result = "pending"
        if result != "pending":
            self.reasons[result] += 1
        if self.detail:
            self.decisions.append(
                {
                    "s": p.s,
                    "t": p.t,
                    "at": stamp,
                    "score": p.score,
                    "seed": int(seed),
                    "old": old or "",
                    "group": linked,
                    "missing": unknown,
                    "scale": factor,
                    "base": base,
                    "verdict": result,
                    "snapshot": json.dumps(
                        state, separators=(",", ":"), allow_nan=False
                    ),
                }
            )


def selects(ideas):
    z = split(ideas)
    return {k: z[source(k)] for k in ARMS}


def simulate(ps, d, specs, rates, lo, hi, kw, arm, links, detail=True):
    counts = Counter((p.t, p.m) for p in ps)

    def factory(*args, **kwargs):
        return Cluster(
            *args, **kwargs, arm=arm, links=links, counts=counts, detail=detail
        )

    return run(
        ps,
        d,
        specs,
        rates,
        policy("guard" if arm == "guard" else "clock", ps, kw),
        lo,
        hi,
        trade_type=Position,
        book_type=factory,
    )


def summary(book):
    daily = Counter()
    for r in book.trades:
        daily[midnight(r["start"])] += r["net"]
    keys = sorted(daily, key=lambda d: (-daily[d], d))
    return {
        "second": date(keys[1]) if len(keys) > 1 else "",
        "ex2": sum(daily[k] for k in keys[2:]),
        "ex5": sum(daily[k] for k in keys[5:]),
        "worst_day": min(daily.values(), default=0.0),
        "peak_reserve": book.maxrisk,
        "peak_group": book.maxlinked,
        "no_data": book.missing,
        "scaled": book.scaled,
        "blocked": book.reasons["overlap"],
    }
