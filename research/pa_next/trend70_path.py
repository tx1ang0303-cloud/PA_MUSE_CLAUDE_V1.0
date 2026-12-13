"""Independent price paths. All cash flows per unit of underlying, including funding."""

from dataclasses import dataclass

from trend70_data import LAST
from trend70_signals import snap


@dataclass
class Result:
    decision: int
    end: int
    tag: str
    entry: float = 0
    exit: float = 0
    trim: str = ""
    partial: float = 0
    part_time: int = 0
    tp: int = 0
    gross: float = 0
    fee: float = 0
    carry: float = 0
    high: float = 0
    floor: float = 0
    gaps: int = 0

    @property
    def net(self):
        return self.gross - self.fee - self.carry


def path(
    p, tick, data, cost=14, slip=0, split=True, cap=LAST, marks=None, recover=False
):
    a, f = data
    d = p.side
    up, dn = (2, 3) if d == 1 else (3, 2)
    i = a[:, 0].searchsorted(p.t)
    deadline = min(cap, p.t + 3600)

    def reject(t, why):
        return Result(0, int(t), why)

    while i < len(a) and a[i, 0] < deadline:
        r = a[i]
        t = int(r[0])
        if t > p.t and t - a[i - 1, 0] != 900:
            return reject(t, "gap")
        if r[5] > 0:
            if d * (r[1] - p.stop) <= 0:
                return reject(t + 900, "invalid")
            if d * (r[up] - p.entry) >= 0:
                e = p.entry + d * max(0, d * (r[1] - p.entry))
                if abs(e - p.entry) > p.entry * 0.0005 + 1e-10:
                    return reject(t + 900, "chase")
                break
            if d * (r[dn] - p.stop) <= 0:
                return reject(t + 900, "invalid")
        i += 1
    else:
        return reject(deadline, "expiry")
    # Stop market approximation. Favorable gaps beyond a target are filled at the target.
    start = t
    z = Result(start, 0, "", entry=e)
    qty = 1.0
    fee = cost / 10000
    z.fee = e * fee
    R = d * (e - p.stop)
    tp1 = snap(e + d * 1.5 * R, tick, d)
    tp2 = snap(e + d * 3 * R, tick, d)
    stop = p.stop
    cut = False
    k = f[:, 0].searchsorted(start, side="right")

    def liquid(x):
        return z.net + qty * (d * (x - e) - fee * x)

    def trim(x, reason):
        nonlocal qty
        z.gross += 0.5 * d * (x - e)
        z.fee += 0.5 * fee * x
        z.trim = reason
        z.partial = x
        z.part_time = t + 900
        qty = 0.5

    def protect():
        # Solve whole-trade net=0 after realized costs and the planned exit charge.
        return snap((d * e - z.net / qty) / (d - fee) / (1 - d * slip / 10000), tick, d)

    while i < len(a) and a[i, 0] < cap:
        r = a[i]
        t = int(r[0])
        if t > start and t - a[i - 1, 0] != 900:
            z.gaps += 1
        while k < len(f) and f[k, 0] <= t:
            z.carry += qty * d * f[k, 1] * a[i - 1, 4]
            k += 1
        real = r[5] > 0
        # A stop is active throughout; adjustments from this bar apply to the next.
        if real and d * (r[1] - stop) <= 0:
            x = r[1] * (1 - d * slip / 10000)
            tag = "gap_stop"
            break
        if cut and real:
            trim(r[1], "defense")
            cut = False
        if real and d * (r[dn] - stop) <= 0:
            x = stop * (1 - d * slip / 10000)
            tag = "protected" if z.tp else "stop"
            break
        if real and split and not z.tp and d * (r[up] - tp1) >= 0:
            if qty == 1:
                trim(tp1, "take")
            z.tp = t + 900
            z.high = max(z.high, liquid(tp1))
            if recover and z.trim == "defense":
                x = tp1
                tag = "recovered"
                break
        if real and d * (r[up] - tp2) >= 0:
            x = tp2
            tag = "target"
            break
        if real and t + 900 >= min(cap, start + 86400):
            x = r[4]
            tag = "horizon" if t + 900 == cap else "time"
            break
        if split:
            if z.tp:
                new = protect()
                if d * (new - stop) > 0:
                    stop = new
                if (t + 900) % 3600 == 0 and i >= 7 and a[i - 7, 0] == t - 6300:
                    edge = min(d * v for v in a[i - 7 : i + 1, dn]) * d
                    trail = snap(edge, tick, -d) - d * tick
                    if d * (trail - stop) > 0:
                        stop = trail
                z.floor = stop
            elif (
                qty == 1
                and real
                and (t + 900) % 3600 == 0
                and d * (r[4] - e) <= -0.5 * R
            ):
                cut = True
        mtm = liquid(r[4])
        z.high = max(z.high, mtm)
        if marks is not None:
            marks[t + 900] = mtm
        i += 1
    else:
        # A boundary at which there is no print is a valuation, never a guaranteed fill.
        x = a[i - 1, 4]
        tag = "mark"
        t = cap - 900
    z.gross += qty * d * (x - e)
    z.fee += qty * fee * x
    z.end = t + 900
    z.tag = tag
    z.exit = x
    z.high = max(z.high, z.net)
    if marks is not None:
        marks[z.end] = z.net
    return z
