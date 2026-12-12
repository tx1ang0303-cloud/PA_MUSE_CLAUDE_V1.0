"""Validation and side-specific sweep over displayed quantity in contracts."""

import math

from verify_minute import require


def sweep(shot, d, qty, limit=None):
    require(d in (-1, 1) and math.isfinite(qty) and qty > 0)
    side = shot["asks" if d == 1 else "bids"]
    need = qty
    value = 0.0
    for px, sz in side:
        if limit is not None and d * (px - limit) > 0:
            break
        filled = min(need, sz)
        value += filled * px
        need -= filled
        if need <= 1e-10 * qty:
            return value / qty
    return None


def validate(shot):
    require(
        shot["snapshot"] <= shot["last"] < shot["at"]
        and shot["at"] - shot["snapshot"] <= 910000
        and shot["changes"] >= 1
    )
    require(shot["bids"][0][0] < shot["asks"][0][0])
    for s, d in [("asks", 1), ("bids", -1)]:
        rows = shot[s]
        require(all(math.isfinite(x + y) and x > 0 and y > 0 for x, y in rows))
        require(all(d * (r[0] - q[0]) > 0 for q, r in zip(rows, rows[1:])))
