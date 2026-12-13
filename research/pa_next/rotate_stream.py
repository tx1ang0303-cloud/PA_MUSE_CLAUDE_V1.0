"""PA63: delayed opportunities in one real-time paper budget. No order interface."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from math import inf, isfinite, nextafter
from pathlib import Path
from types import SimpleNamespace

from edge_budget import shock_rate
from equity_paths import extension
from equity_study import select
from minute import unit
from protect_study import cap_request
from quota_check import check_state
from quota_stream import CASES, Balance, Tape, least_pair, mixed, reconcile, schedule
from quota_study import trial
from room_forecast import cutoff
from verify_minute import require, same

MODES = ("base", "merge", "earned", "after", "vote", "upgrade")


def manifest():
    extension()
    raw = (
        Path(__file__)
        .with_name("rotate63_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "1c7c7c84072cbf4bbcddedbc6ab82d7d3a2458dbf22643ed0d30f8fcb4d691a7"
    )


@dataclass(frozen=True)
class Candidate:
    rank: int
    value: float
    agrees: bool

    def __post_init__(self):
        if (
            type(self.rank) is not int
            or not 1 <= self.rank <= 24
            or type(self.agrees) is not bool
            or not 0 < self.value < inf
        ):
            raise ValueError("invalid candidate")


@dataclass(frozen=True)
class Miss:
    stamp: int
    key: str
    value: float

    def __post_init__(self):
        if (
            type(self.stamp) is not int
            or self.stamp <= 0
            or not self.key
            or not 0 < self.value < inf
        ):
            raise ValueError("invalid comparison")


def candidate(p, r):
    if (
        not 1 <= int(r["rank"]) <= 24
        or not all(int(r[v]) == 1 for v in ("pattern", "prior", "legacy", "standard"))
        or int(r["stamp"]) != p.end
        or int(r["cutoff"]) != cutoff(p.end)
        or r["key"] != p.key
        or r["symbol"] != p.symbol
        or r["market"] != p.market
        or int(r["n"]) < 15
        or int(r["both"]) not in (0, 1)
    ):
        raise ValueError("inadmissible forecast")
    value = (
        float(r["standard_value"]) * unit(p) / (shock_rate(p, 0.02) * p.entry * 1.001)
    )
    agrees = bool(int(r["both"]))
    if (
        not isfinite(value)
        or value <= 0
        or (agrees and not 0 < float(r["both_value"]) < inf)
    ):
        raise ValueError("forecast must be positive")
    return Candidate(int(r["rank"]), value, agrees)


def universe(db, flags, group, panel):
    main, fa = select(flags, db, group, panel, "primary")
    other, fb = select(flags, db, group, panel, "reserve")
    require(fa.keys().isdisjoint(fb))
    scores = {}
    for part, rows in ((main, fa), (other, fb)):
        for p in part:
            if int(rows[p.key]["prior"]):
                scores[p.key] = candidate(p, rows[p.key])
    seq = [p for p in db.plans.values() if p.key in scores]
    require(all(p.expiry == p.end + 900 for p in seq) and len(seq) == len(scores))
    return [p for p in main if int(fa[p.key]["legacy"])], seq, scores


def reference(db, book, primary, scores, t):
    seq = [p for p in primary if p.end >= t]
    keep = {p.key for p in seq if p.key in scores}
    for a, results, state in trial(db, book, seq, keep, t, arms=("bounded",)):
        if a == "bounded":
            check_state(db, book, state)
            return results
    raise ValueError("no primary control")


def decide(mode, x, now, miss, *, busy, profitable, cross):
    if (
        mode not in MODES
        or not 12 < x.rank <= 24
        or type(now) is not int
        or now <= 0
        or any(type(v) is not bool for v in (busy, profitable, cross))
        or (miss and miss.stamp >= now)
    ):
        raise ValueError("invalid fallback clock or pool")
    if busy:
        return "occupied"
    if cross:
        return "mixed"
    if mode == "base":
        return "primary_only"
    if mode != "merge" and not profitable:
        return "no_surplus"
    if mode in ("after", "vote", "upgrade"):
        if miss is None or cutoff(miss.stamp) != cutoff(now):
            return "no_miss"
        if mode in ("vote", "upgrade") and not x.agrees:
            return "unconfirmed"
        if mode == "upgrade" and x.value <= miss.value:
            return "not_better"
    return "eligible"


def latest_miss(t, rows, scores):
    if any(x["stamp"] != t for x in rows):
        raise ValueError("stale batch")
    if any(x["qty"] for x in rows):
        return None
    lost = [
        r["key"] for r in rows if r["pair_risk"] > r["each"] + 1e-10 and r["slots"] > 0
    ]
    if not lost:
        return None
    best = min(lost, key=lambda k: (-scores[k].value, scores[k].rank, k))
    return Miss(t, best, scores[best].value)


def run(db, book, seq, scores, t, base, mode):
    if mode not in MODES:
        raise ValueError("unknown comparison")
    require(set(base) == set(CASES))
    tape = Tape(db, book)
    meta = book.tape.meta
    cash = {c: Balance() for c in CASES}
    sent = {}
    logs = []
    rows = []
    replay = []
    miss = None
    prev = t - 1
    for stamp, group in groupby(seq, key=lambda p: p.end):
        require(stamp > prev)
        prev = stamp
        batch = list(group)
        if miss and cutoff(miss.stamp) != cutoff(stamp):
            miss = None
        held = tape.advance(stamp, cash)
        core = [p for p in batch if scores[p.key].rank <= 12]

        def order(p):
            return (-scores[p.key].value, scores[p.key].rank, p.key)

        alternate = sorted((p for p in batch if scores[p.key].rank > 12), key=order)
        minimum = min(z.cash for z in cash.values())
        cross = mixed(cash)

        def record(
            p,
            r,
            role,
            reason,
            stamp=stamp,
            miss=miss,
            held=held,
            minimum=minimum,
            cross=cross,
        ):
            x = scores[p.key]
            logs.append(
                {
                    "key": p.key,
                    "symbol": p.symbol,
                    "market": p.market,
                    "stamp": stamp,
                    "rank": x.rank,
                    "role": role,
                    "agrees": int(x.agrees),
                    "value": x.value,
                    "prev": miss.key if miss else "",
                    "benchmark": miss.value if miss else 0.0,
                    "prior_time": miss.stamp if miss else 0,
                    "held": len(held),
                    "balance": minimum,
                    "mixed": int(cross),
                    "room": r["each"],
                    "need": r["pair_risk"],
                    "pair": r["pair"],
                    "cap": r["ceiling"],
                    "qty": r["qty"] if reason == "ok" else 0.0,
                    "why": reason,
                }
            )

        def issue(selected, sizes, stamp=stamp, held=held, core=core):
            for x in selected:
                p = x.request.plan
                k = p.key
                q, risk, m = sizes[k]
                require(k not in sent)
                if scores[k].rank <= 12:
                    for v in base.values():
                        a, b, n = v.bids[k]
                        require(a == stamp and q <= n and m <= b)
                else:
                    same(q, least_pair(p, meta[p.symbol])[0])
                    require(not held and not core)
                sent[k] = (stamp, m, q)
                tape.issue(x, q, risk, m)

        if core:
            limits = {
                p.key: min(
                    cap_request(p, db.caps[p.key], v.bids.get(p.key))
                    for v in base.values()
                )
                for p in core
            }
            chosen, sizes, trace = schedule(
                stamp, core, held, meta, db.guards, limits, cash, "full"
            )
            main_trace = trace
            replay.extend(core)
            rows.extend(trace)
            for p, r in zip(core, trace, strict=True):
                require(p.key == r["key"])
                record(p, r, "primary", r["why"])
            issue(chosen, sizes)
        issued = False
        for p in alternate:
            k = p.key
            why = decide(
                mode,
                scores[k],
                stamp,
                miss,
                busy=bool(held),
                profitable=minimum > 500,
                cross=cross,
            )
            if core:
                why = "primary_batch"
            if issued:
                why = "lower_priority"
            _, least = least_pair(p, meta[p.symbol])
            cap = min(db.caps[k], nextafter(least, inf))
            chosen, sizes, trace = schedule(
                stamp,
                [p],
                held,
                meta,
                db.guards,
                {k: cap if why == "eligible" else 0.0},
                cash,
                "full",
                band=True,
            )
            (r,) = trace
            if why == "eligible":
                why = r["why"]
            record(p, r, "standby", why)
            if chosen:
                require(len(chosen) == 1 and not issued and why == "ok")
                issued = True
                rows.append(r)
                replay.append(p)
                issue(chosen, sizes)
        if core:
            miss = latest_miss(stamp, main_trace, scores)
        if issued:
            miss = None
    tape.advance(max([t, tape.clock, *tape.events]) + 60, cash)
    require(not tape.events)
    state = SimpleNamespace(bids=sent, fills=tape.fills, books=cash, rows=rows)
    check_state(db, book, state)
    results = reconcile(db, book, replay, t, state)
    if mode == "base":
        for c, x in results.items():
            require(x.bids == base[c].bids and x.tx.keys() == base[c].tx.keys())
            for f, v in base[c].v.items():
                same(x.v[f], v)
    return results, logs
