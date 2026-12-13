"""Single-pass synchronization of six settled-cash books. Simulation only."""

from collections import defaultdict
from decimal import ROUND_CEILING
from decimal import Decimal as D
from hashlib import sha256
from itertools import groupby
from math import fsum, inf, isfinite, nextafter
from pathlib import Path
from types import SimpleNamespace

from account import choose, day
from basis_study import extension
from clock_agree import CASES
from edge_budget import shock_rate
from protect_study import cap_request
from runner_ledger import agree, cycle
from verify_minute import require, same
from window_account import Exposure

ARMS = (
    "prior",
    "stream",
    "direct",
    "reserve",
    "bounded",
    "minimum",
    "band",
    "band_half",
    "band_open",
    "band_stream",
)


def manifest():
    extension()
    require(
        sha256(
            Path(__file__)
            .with_name("quota60_band.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "3d1c66208ad4667a5eedecad1966202195933fa7c66509cf15173d3e6102e982"
    )
    require(
        sha256(
            Path(__file__)
            .with_name("quota60_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "6f86b2ef43b637db629db7cf761af13bdaf56de2a304d954d5aabc8f0479fe5b"
    )


class Balance:
    """The only input to this cash ledger is a timestamped, realized change."""

    def __init__(self):
        self.cash = self.high = self.open = 500.0
        self.clock = 0
        self.session = None
        self.locked = False

    def settle(self, t, change):
        if type(t) is not int or t < self.clock or t <= 0 or not isfinite(change):
            raise ValueError("bad cash event")
        if day(t) != self.session:
            self.session = day(t)
            self.open = self.cash
            self.locked = False
        self.clock = t
        self.cash += change
        require(isfinite(self.cash))
        self.high = max(self.cash, self.high)
        self.locked |= self.cash <= 0.9925 * self.open

    @property
    def floor(self):
        return 500 + (self.high - 500) / 2 if self.high > 500 else 493.75

    def space(self, held):
        if held < 0 or not isfinite(held):
            raise ValueError("invalid exposure")
        if self.locked:
            return 0.0
        return max(0.0, min(0.0125 * self.cash, self.cash - self.floor) - held)


def least_pair(p, spec):
    step, minimum, face = (D(spec[name]) for name in ("lotSz", "minSz", "ctVal"))
    if not all(x.is_finite() and x > 0 for x in (step, minimum, face)):
        raise ValueError("invalid contract")
    size = 2 * step * (minimum / step).to_integral_value(rounding=ROUND_CEILING)
    amount = face * D(str(p.entry)) * D("1.001") * size
    return float(size), float(amount)


def size_cap(kind, active, rate, least, hard, share):
    if (
        kind not in ("full", "reserve", "minimum")
        or type(active) is not bool
        or not all(isfinite(x) for x in (rate, least, hard, share))
        or min(rate, least) <= 0
        or min(hard, share) < 0
    ):
        raise ValueError("bad quota")
    if not active or kind == "full":
        return hard
    # Can never make a sub-minimum order legal by rounding UP the hard budget.
    pair = nextafter(least, inf)
    return min(hard, pair if kind == "minimum" else max(pair, share / rate))


def mixed(books):
    if set(books) != set(CASES):
        raise ValueError("fee coverage")
    best, worst = books[7, 0].high, books[19, 5].high
    require(
        all(
            500 <= z.high <= best + 1e-9 and z.high >= worst - 1e-9
            for z in books.values()
        )
    )
    return best > 500 >= worst


def schedule(now, block, held, meta, guards, quotes, books, kind, band=False):
    if type(band) is not bool:
        raise ValueError("band flag")
    if set(books) != set(CASES) or not block or len(held) > 5:
        raise ValueError("incomplete shadow state")
    if any(z.clock != now for z in books.values()) or any(p.end != now for p in block):
        raise ValueError("stale decision")
    if any(x.owner != "system" or x.request is None for x in held):
        raise ValueError("unknown existing exposure")
    used = fsum(shock_rate(x.request.plan, 0.02) * x.margin for x in held)
    cells = {c: z.space(used) for c, z in books.items()}
    binding = min(CASES, key=lambda c: cells[c])
    cross = mixed(books)
    slack = 0.0 if band and cross else cells[binding]
    active = any(z.high > 500 for z in books.values())
    cash = min(v.cash for v in books.values())
    slots = min(5 - len(held), len(block))
    each = min(cash * 0.0025, slack / slots) if slots else 0.0
    share = slack / max(2, slots)
    rows = []
    caps = {}
    for p in block:
        k = p.key
        rate = shock_rate(p, 0.02)
        q, least = least_pair(p, meta[p.symbol])
        limit = min(quotes[k], each / rate)
        caps[k] = size_cap(kind, active, rate, least, limit, share)
        rows.append(
            {
                "key": k,
                "stamp": now,
                "symbol": p.symbol,
                "held": len(held),
                "nblock": len(block),
                "used": used,
                "fee": binding[0],
                "extra": binding[1],
                "cash": cash,
                "peak": books[binding].high,
                "balance": books[binding].cash,
                "floor": books[binding].floor,
                "slack": slack,
                "discrete": cells[binding],
                "mixed": int(cross),
                "guard": int(band),
                "slots": slots,
                "each": each,
                "activated": int(active),
                "rate": rate,
                "pair": q,
                "pair_risk": least * rate,
                "ceiling": quotes[k],
                "hard": limit,
                "cap": caps[k],
            }
        )
    chosen, sizes, swaps, _ = choose(
        now, block, held, cash, meta, "batch", caps, side_limits=guards
    )
    require(not swaps and len(chosen) <= slots)
    accepted = {x.request.plan.key for x in chosen}
    for r in rows:
        k = r["key"]
        q, _, m = sizes[k] if k in accepted else (0.0, 0.0, 0.0)
        why = (
            "ok"
            if q
            else "band"
            if band and cross
            else "no_slot"
            if not slots
            else "floor"
            if r["pair_risk"] > each + 1e-10
            else "ceiling"
            if r["ceiling"] * r["rate"] + 1e-10 < r["pair_risk"]
            else "other"
        )
        r.update(qty=q, risk=r["rate"] * m, why=why)
        require(m <= r["cap"] + 1e-8 and r["risk"] <= each + 1e-8)
    require(fsum(x["risk"] for x in rows) <= slack + 1e-8)
    return chosen, sizes, rows


class Tape:
    """Release orders and deliver cash receipts only when their timestamps arrive."""

    def __init__(self, db, book):
        self.db, self.book = db, book
        self.events = defaultdict(lambda: defaultdict(list))
        self.live = {}
        self.fills = {}
        self.clock = 0

    def advance(self, t, books):
        require(t > self.clock)
        for stamp in sorted(x for x in self.events if x <= t):
            batch = self.events.pop(stamp)
            for case, ledger in books.items():
                if batch.get(case):
                    ledger.settle(stamp, fsum(batch[case]))
        self.clock = t
        for ledger in books.values():
            ledger.settle(t, 0.0)
        self.live = {k: v for k, v in self.live.items() if v.until > t}
        return [v.slot(t) for v in self.live.values()]

    def issue(self, x, q, risk, margin):
        p = x.request.plan
        k = p.key
        require(p.end == self.clock and k not in self.live)
        z = self.db.pending[k]
        end, hit = z.release, 0
        if z.reason == "trigger" and k in self.book.bank["halves"]:
            e = self.book.bank["halves"][k]
            end, hit = e["exit_end"], e["entry_time"]
            require(z.hit == hit and hit >= self.clock and hit + 60 == z.release)
            self.fills[k] = q
            for case in CASES:
                for stamp, _, v in self.book.quote("halves", k, q, *case).cash:
                    require(self.clock < stamp <= end)
                    self.events[stamp][case].append(v)
        self.live[k] = Exposure(x, end, hit, 0.0, risk, margin)


def stream(db, book, seq, start, ref, kind="full", band=False):
    require(set(ref) == set(CASES) and all(p.end >= start for p in seq))
    engine = Tape(db, book)
    meta = book.tape.meta
    requests = {}
    rows = []
    books = {case: Balance() for case in CASES}
    for now, g in groupby(seq, key=lambda p: p.end):
        block = list(g)
        held = engine.advance(now, books)
        limits = {
            p.key: min(cap_request(p, db.caps[p.key], ref[c].get(p.key)) for c in CASES)
            for p in block
        }
        chosen, sizes, trace = schedule(
            now, block, held, meta, db.guards, limits, books, kind, band
        )
        rows.extend(trace)
        for x in chosen:
            p = x.request.plan
            k = p.key
            q, risk, m = sizes[k]
            require(k not in requests)
            for c in CASES:
                t, amount, qty = ref[c][k]
                require(t == now and q <= qty and m <= amount)
            requests[k] = (now, m, q)
            engine.issue(x, q, risk, m)
    engine.advance(max([start, engine.clock, *engine.events.keys()]) + 60, books)
    require(not engine.events)
    return SimpleNamespace(bids=requests, fills=engine.fills, rows=rows, books=books)


def reconcile(db, book, seq, start, state):
    # Independent historical engine replay must accept this exact schedule.
    out = cycle(
        db, book, seq, "halves", start, "first_gain", dict.fromkeys(CASES, state.bids)
    )
    for case, r in out.items():
        require(
            r.bids == state.bids
            and state.fills == {k: x["qty"] for k, x in r.tx.items()}
        )
        same(r.v["net"] + 500, state.books[case].cash)
    return agree(db, book, seq, "halves", start, "first_gain", out)
