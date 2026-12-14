"""After-the-fact diagnostics only. No output is passed to admission logic."""

from decimal import ROUND_CEILING, Decimal

from edge93_audit import bars
from edge93_signal import Trade
from slots99_book import prices
from swing87_engine import policy
from trend70_account import size
from verify_minute import require


def minimum(p, spec):
    lot = Decimal(spec["lotSz"])
    units = (Decimal(spec["minSz"]) / lot).to_integral_value(rounding=ROUND_CEILING)
    lots = 2 * max(1, units) * lot
    e, r = prices(p)
    q = float(lots) * float(spec["ctVal"])
    return {
        "min_lots": float(lots),
        "min_loss_reserve": q * r,
        "min_nominal": q * max(e, p.entry),
    }


def envelope(a, f, step, hi, fill, start, d, cap):
    # Include the entry candle's whole wick even if it predates the fill.
    i = int(a[:, 0].searchsorted(min(start + 259200 - step, hi)))
    while i < len(a) and a[i, 0] < hi and a[i, 5] <= 0:
        i += 1
    until = min(hi, int(a[i, 0]) + step) if i < len(a) else hi
    b = bars(a, start, until)
    b = b[b[:, 5] > 0]
    require(len(b) and b[0, 0] == start)
    fav = float(max(d * b[:, 2 if d > 0 else 3]))
    carry = max(b[:, 2]) * sum(max(0.0, -d * z[1]) for z in bars(f, start + 1, until))
    return until, max(0.0, fav - d * fill + carry) * cap


def isolate(p, specs, data, rates, opts, hi):
    s = p.s
    spec = specs[s]
    a, f = data[s]
    sizing = size(p, spec, 500.0, 0.0, 0.0)
    result = {
        "s": s,
        "t": p.t,
        "side": p.side,
        "source": p.source,
        "m": p.m,
        **minimum(p, spec),
        "lots": 0.0,
        "u": 0.0,
        "risk": 0.0,
        "state": "budget",
        "start": 0,
        "fill": 0.0,
        "end": 0,
        "exit": 0.0,
        "net": 0.0,
        "back": 0.0,
        "until": 0,
        "envelope": 0.0,
        "gaps": 0,
    }
    if sizing is None:
        return result
    rule = policy("clock", [p], opts)
    step = rule.bar
    z = Trade(p, rule, float(spec["tickSz"]), sizing, specs=specs)
    idx = int(a[:, 0].searchsorted(p.t))
    result.update(lots=sizing[0], u=sizing[1], risk=sizing[2])
    for t in range(p.t, hi, step):
        if not z.start and t >= p.initial + 28800:
            result.update(state="expiry")
            return result
        real = idx < len(a) and a[idx, 0] == t
        z.step(t, a[idx] if real else None, rates[s].get(t, 0.0), t + step == hi)
        idx += int(real)
        if z.tag:
            result.update(state=z.tag)
            if z.start:
                r = z.ledger()
                until, cap = envelope(
                    a, f, step, hi, r["fill"], r["start"], p.side, sizing[1]
                )
                require(r["end"] <= until and r["net"] <= cap + 1e-8)
                result.update(until=until, envelope=cap)
                result.update(
                    {
                        k: r[k]
                        for k in ("fill", "start", "end", "exit", "back", "net", "gaps")
                    }
                )
            return result
    result.update(state="end")
    return result
