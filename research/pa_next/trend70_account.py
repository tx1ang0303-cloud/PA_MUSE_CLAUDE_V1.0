"""Five shared pending or filled slots, no access to the actual account."""

from collections import Counter, defaultdict
from dataclasses import asdict
from decimal import Decimal
from itertools import groupby
from math import floor

from trend70_data import date
from trend70_path import path


def size(p, x, base, exposure, reserved, exact=0):
    d = p.side
    e = p.entry * (1 + d * 0.0005)
    stop = (p.stop - d * 0.02 * p.entry) * (1 - d * 0.0005)
    risk = d * (e - stop) + 0.0019 * (e + stop)
    if min(base, risk, stop) <= 0:
        return None
    group = float(x["lotSz"]) * 2
    ct = float(x["ctVal"])
    possible = min(0.0025 * base, 0.0125 * base - reserved) / risk
    possible = min(possible, (0.90 * base - exposure) / max(e, p.entry))
    n = floor(possible / (group * ct))
    lots = Decimal(str(x["lotSz"])) * n * 2
    if exact:
        if (
            exact not in (100, 200)
            or lots < exact
            or Decimal(exact) % (2 * Decimal(str(x["lotSz"])))
        ):
            return None
        lots = Decimal(exact)
    if n < 1 or lots < 2 * Decimal(str(x["minSz"])):
        return None
    units = float(lots) * ct
    return float(lots), units, units * risk, units * max(e, p.entry)


def account(
    ps,
    data,
    specs,
    lo,
    hi,
    cost=14,
    slip=0,
    split=True,
    guard=False,
    recover=False,
    exact=0,
):
    trades = []
    reject = Counter()
    active = {}
    curve = defaultdict(float)
    cash = peak = initial = 500.0
    today = 0
    for t, batch in groupby(ps, key=lambda p: p.t):
        if not lo <= t < hi:
            continue
        # Earlier hourly pending orders expire at or before the next decision hour.
        for s, h in sorted(active.items(), key=lambda pair: pair[1]["end"]):
            if h["end"] > t:
                continue
            cash += h["net"]
            peak = max(peak, cash)
            del active[s]
        midnight = (t + 28800) // 86400 * 86400 - 28800
        if midnight != today:
            initial = 500 + sum(h["net"] for h in trades if h["end"] <= midnight)
            today = midnight
        # Resolve simultaneous pending proposals in descending score before any fill.
        for p in sorted(batch, key=lambda p: (-p.score, p.s)):
            if p.s in active:
                reject["occupied"] += 1
                continue
            if len(active) >= 5:
                reject["five"] += 1
                continue
            if cash <= initial * 0.9925:
                reject["day"] += 1
                continue
            base = min(cash, 500.0)
            exposure = sum(h["nominal"] for h in active.values())
            reserved = sum(h["risk"] for h in active.values())
            q = size(p, specs[p.s], base, exposure, reserved, exact)
            if q is None:
                reject["size"] += 1
                continue
            lots, u, risk, nominal = q
            if (
                guard
                and peak > 500
                and cash - reserved - risk < 500 + (peak - 500) * 0.5
            ):
                reject["lock"] += 1
                continue
            marks = {}
            z = path(
                p,
                float(specs[p.s]["tickSz"]),
                data[p.s],
                cost,
                slip,
                split,
                hi,
                marks,
                recover,
            )
            h = {"end": z.end, "net": z.net * u, "nominal": nominal, "risk": risk}
            active[p.s] = h
            if not z.decision:
                reject[z.tag] += 1
                continue
            last = 0.0
            for stamp, mtm in marks.items():
                curve[stamp] += (mtm - last) * u
                last = mtm
            trades.append(
                {
                    **asdict(p),
                    **asdict(z),
                    "trigger": p.entry,
                    "lots": lots,
                    "u": u,
                    "pnl": z.gross * u,
                    "charges": z.fee * u,
                    "funding": z.carry * u,
                    "peak": z.high * u,
                    "back": (z.high - z.net) * u if z.high > 0 else 0.0,
                    "slots": len(active),
                    "book": risk + reserved,
                    "exposure": nominal + exposure,
                    "base": base,
                    **h,
                }
            )
    return trades, dict(reject), curve


def stats(trades, reject, curve, lo, hi):
    net = sum(h["net"] for h in trades)
    by = defaultdict(float)
    for t in range(lo, hi, 86400):
        by[date(t)[:7]] += 0.0
    for h in trades:
        by[date(h["end"] - 1)[:7]] += h["net"]
    amount = high = 500.0
    dd = 0.0
    under = 0
    for t, v in sorted(curve.items()):
        amount += v
        high = max(high, amount)
        dd = max(dd, 1 - amount / high)
        under = min(under, amount - 500)
    if abs(amount - net - 500) > 1e-7:
        raise ValueError("curve mismatch")
    streak = longest = 0
    for h in sorted(trades, key=lambda z: z["end"]):
        streak = 0 if h["net"] >= 0 else streak + 1
        longest = max(streak, longest)

    def n(cond):
        return sum(1 for h in trades if cond(h))

    def total(k):
        return sum(h[k] for h in trades)

    return {
        "orders": len(trades) + sum(reject.values()),
        "filled": len(trades),
        "up": n(lambda h: h["net"] > 0),
        "crypto": n(lambda h: h["m"] == "crypto"),
        "stock": n(lambda h: h["m"] == "stock"),
        "net": net,
        "pct": net / 5,
        "gross": total("pnl"),
        "fee": total("charges"),
        "funding": total("funding"),
        "tp": n(lambda h: h["tp"]),
        "tp_loss": n(lambda h: h["tp"] and h["net"] < -1e-8),
        "protected": n(lambda h: h["tag"] == "protected"),
        "cut": n(lambda h: h["trim"] == "defense"),
        "worst": min((h["net"] for h in trades), default=0),
        "streak": longest,
        "dd": dd * 100,
        "maxslots": max((h["slots"] for h in trades), default=0),
        "leak": total("back"),
        "gaps": total("gaps"),
        "over": n(lambda h: h["net"] < -h["risk"] - 1e-7),
        "posmo": sum(v > 0 for v in by.values()),
        "months": len(by),
        "exbest": net - max(by.values()),
        "lock": reject.get("lock", 0),
    }
