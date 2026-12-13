"""Collect immutable decisions and specify the extra public price windows required."""

from functools import lru_cache

import numpy as np

from balance_study import StudyTape
from chain_study import load
from compare import loadcsv
from follow import EXTRA, POLICIES, decide
from verify_minute import require, same


def choose(src, bank):
    periods, pending, _, pools = load(src, bank)
    seq, caps, _ = pools["focus"]
    rows = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    plans = {p.key: p for p in seq}
    require(len(plans) == len(seq))
    extra = []
    logs = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for p in seq:
            k, s, y = p.key, p.symbol, periods[p.key]
            a, f = tape.prices(y, s)
            i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
            b = a[i:j]
            require(np.array_equal(b[:, 0], np.arange(p.end - 900, p.expiry, 60)))
            times = set()
            rec = dict(key=k, symbol=s, market=p.market, end=p.end, side=p.side)
            for m in POLICIES:
                r = decide(p, m, b, owner="system")
                if m == "focus":
                    same(caps[k], r.cap)
                    require(r.hit == pending[k].hit)
                elif m not in EXTRA and r.hit:
                    times.add(r.arm)
                rec[m] = p.entry
                for field in ("probe", "arm", "hit", "reason", "cap"):
                    rec[m + "_" + field] = getattr(r, field)
            logs.append(rec)
            if times:
                extra.append((p, y, [(p, t) for t in sorted(times)], rows[k], f))
    return {m: plans for m in POLICIES}, logs, extra
