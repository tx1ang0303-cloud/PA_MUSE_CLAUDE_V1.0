"""PA68. Plan one passive limit before an equal split. No exchange access."""

from dataclasses import replace
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

from cash67_engine import manifest as parent
from cushion_panel import at
from minute import unit
from proof66_entry import Waiting, levels
from proof66_paths import build
from quota_check import stress
from runner_ledger import Valuation
from verify_minute import require, same

POLICIES = ("half", "toll", "both", "gap", "gate")
MODES = ("paid_guard", "paid", "lag_guard")


def manifest():
    parent()
    raw = (
        Path(__file__)
        .with_name("quote68_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "34cf4d1896db848f30e0db15e761ff9e09bd38b778d6725f3c45d17c0b899d41"
    )


def limit(p, tick, policy, *, owner):
    """Worst permissible fill. Only pre-signal prices, no subsequent bar or close."""
    if (
        owner != "system"
        or policy not in POLICIES
        or not p.gate
        or isinstance(tick, bool)
    ):
        raise ValueError("invalid scope")
    levels(p, tick)
    d = p.side
    e, s, a, h = (D(str(v)) for v in (p.entry, p.stop, p.partial, tick))
    if e % h or s % h or a % h:
        raise ValueError("off grid")
    den = 10000 + 19 * d
    bounds = [e]
    if policy in ("half", "both", "gap", "gate"):
        exit_stop = s - (D(".02") * e * d if policy == "gap" else 0)
        if exit_stop <= 0:
            return None
        bounds.append(((10000 - 19 * d) * a + (10000 - 24 * d) * exit_stop) / (2 * den))
    if policy in ("toll", "both"):
        bounds.append(e * (10000 - 24 * d) / den)
    worst = min(bounds) if d == 1 else max(bounds)
    quote = h * (worst / h).to_integral_value(
        rounding=ROUND_FLOOR if d == 1 else ROUND_CEILING
    )
    if d * (quote - s) <= 0 or (policy == "gate" and quote != e):
        return None
    require(d * (quote - e) <= 0)
    return float(quote)


def observe(p, tick, q, mode, rows, *, owner):
    """PA66 original trigger through activation. Change only the resting limit."""
    if (
        mode not in MODES
        or not isfinite(q)
        or not p.side * p.stop < p.side * q <= p.side * p.entry
        or D(str(q)) % D(str(tick))
    ):
        raise ValueError("invalid limit")
    w = Waiting(p, tick, "lag" if mode == "lag_guard" else "paid", owner=owner)
    for row in rows:
        if w.arm and w.clock >= w.arm and w.p is p:
            w.p = replace(p, entry=q)
        result = w.update(row)
        if result is not None:
            return result
    raise ValueError("incomplete entry window")


def post(p, row, tape, mode, x, px, base):
    tick = float(tape.meta[p.symbol]["tickSz"])
    r = observe(p, tick, px, mode, x, owner="system")
    e = None
    if r.hit:
        require(base and r.hit >= base["entry_time"])
        q = replace(p, entry=px)
        e = build(q, row, tape, "paid" if mode == "paid" else "paid_guard", r)
        require(
            e
            and not e["missing"]
            and e["entry_time"] == r.hit
            and e["entry"] == px
            and e["initial_stop"] == p.stop
            and e["half"] == p.partial
            and e["target"] == p.target
            and p.side * (px - p.entry) <= 0
        )
    return r, e


class Reserved(Valuation):
    """Translate a path measured in execution-price R into the original reservation R."""

    def __init__(self, tape, bank, plans):
        super().__init__(tape, bank)
        self.plans = plans

    def _quote(self, arm, k, qty, fee, extra):
        q = super()._quote(arm, k, qty, fee, extra)
        e = self.bank["halves"][k]
        base = unit(self.plans[k])
        rate = e["unit"] / base
        q.info = dict(
            q.info, net_r=q.info["net_r"] * rate, stress_r=q.info["stress_r"] * rate
        )
        same(
            q.net,
            q.info["net_r"] * base * qty * float(self.tape.meta[e["symbol"]]["ctVal"]),
        )
        return q


def make(db, book, seq, tape, mode, policy):
    if policy not in POLICIES or mode not in MODES:
        raise ValueError("invalid policy")
    pending = {}
    bank = {}
    caps = {}
    log = []
    for p in seq:
        k = p.key
        spec = tape.meta[p.symbol]
        tick = float(spec["tickSz"])
        px = limit(p, tick, policy, owner="system")
        old = book.bank["halves"].get(k)
        orig = db.pending[k]
        tag = {
            "mode": mode,
            "policy": policy,
            "key": k,
            "symbol": p.symbol,
            "market": p.market,
            "side": p.side,
            "stamp": p.end,
            "entry": p.entry,
            "stop": p.stop,
            "one": p.partial,
            "tick": tick,
            "old": orig.hit,
            "quote": px,
        }
        if px is None:
            log.append(dict(**tag, why="ineligible", armed=0, hit=0))
            continue
        # Retain the original worst fill and hard stop in the reservation ledger.
        # For an improved short quote, also reduce the nominal capacity if necessary.
        caps[k] = db.caps[k] * min(1.0, p.entry / px)
        if px == p.entry:
            r = orig
            if old:
                bank[k] = old
            armed = None
        else:
            m, _ = tape.prices("range", p.symbol)
            x = at(m, p.end, p.expiry)
            rec, e = post(p, db.table[k], tape, mode, x, px, old)
            r = rec.reserve(p, caps[k])
            armed = rec.armed
            if e:
                bank[k] = e
        pending[k] = r
        require(bool(r.hit) == (k in bank))
        if r.hit:
            require(0 < orig.hit <= r.hit and r.hit < p.expiry)
            same(px, bank[k]["entry"])
            d = p.side
            adverse = p.stop - 0.02 * d * p.entry
            require(
                d * (px - adverse) + 0.0019 * (px + adverse)
                <= stress(p, spec, 1) / float(spec["ctVal"]) + 1e-10
            )
        log.append(dict(**tag, why=r.reason, armed=armed, hit=r.hit))
    view = SimpleNamespace(**dict(vars(db), pending=pending, caps=caps))
    return view, Reserved(tape, {"halves": bank}, db.plans), log
