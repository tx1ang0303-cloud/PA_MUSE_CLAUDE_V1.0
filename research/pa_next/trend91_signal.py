"""An entry-time micro measuring gap using closed bars only."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from tranche90_extra import check as parent
from verify_minute import require

ARMS = ("base", "bank", "route", "reverse", "intact", "absent")


def check():
    parent()
    b = Path(__file__).with_name("trend91_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(b.encode()).hexdigest()
        == "624f4811c4514d27f84f4557b5695f38983e9f0a6e70be54689bcbcafca73ccd"
    )


def gap(a, t, d):
    j = int(a[:, 0].searchsorted(t))
    x = a[max(0, j - 16) : j]
    require(
        d in (-1, 1)
        and len(x) == 16
        and np.array_equal(x[:, 0], np.arange(t - 14400, t, 900))
    )
    if x[-1, 5] <= 0:
        return 0
    h = d * x[:, 2 if d > 0 else 3]
    low = d * x[:, 3 if d > 0 else 2]
    for i in range(14, 0, -1):
        if min(x[i - 1 : i + 2, 5]) <= 0:
            continue
        body = d * (x[i, 4] - x[i, 1])
        if body <= 0 or 2 * body < h[i] - low[i]:
            continue
        level = h[i - 1]
        if d * x[-1, 4] > level and min(low[i + 1 :][x[i + 1 :, 5] > 0]) >= level:
            return int(x[i + 1, 0] + 900)
    return 0


def choose(arm, stamp):
    require(arm in ARMS)
    if (arm == "intact" and not stamp) or (arm == "absent" and stamp):
        return None
    if arm == "base" or arm == "route" and stamp or arm == "reverse" and not stamp:
        return "base"
    return "brake_bank"
