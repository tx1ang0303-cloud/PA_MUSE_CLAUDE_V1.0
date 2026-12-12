"""Incremental pre-sale manager for system paper positions, with a simultaneous reference exit."""

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

from exits import grid, ratchet
from stage_exit import debit_rate
from verify_minute import require

RULES = ("staged", "collect", "patient", "cut", "dual")
MODES = (*RULES, "drive", "adapt")
PRESSURE = 0.0019
CUSHION = 0.0005


def impulse(p, b):
    """Two consecutive directional closes through the previous extreme."""
    require(len(b) == 3 and b[-1, 0] == p.extreme_end and p.extreme_end < p.end)
    d = p.side
    require(
        d in (-1, 1)
        and all(
            x[5] > 0 and 0 < x[3] <= min(x[1], x[4]) <= max(x[1], x[4]) <= x[2]
            for x in b
        )
    )
    for prior, now in zip(b[:-1], b[1:], strict=True):
        require(prior[0] < now[0] and prior[6] + 1 == now[6])
        o, h, l, c = now[1:5]
        through = prior[2 if d == 1 else 3]
        if (
            d * (c - o) <= 0
            or d * (c - through) <= 0
            or d * (2 * Decimal(str(c)) - Decimal(str(h)) - Decimal(str(l))) < 0
        ):
            return False
    return True


@dataclass(frozen=True)
class Fill:
    kind: str
    signal: int
    at: int
    price: float


class Scale:
    """Observe completed prints. The next opening print is binding, even after reversal."""

    def __init__(self, mode, side, entry, trigger, unit, tick, *, owner):
        if (
            owner != "system"
            or mode not in RULES[1:]
            or type(side) != int
            or side not in (-1, 1)
            or not all(isfinite(v) and v > 0 for v in (entry, trigger, unit, tick))
        ):
            raise ValueError("invalid system scale request")
        self.mode = mode
        self.d = side
        self.entry = entry
        self.trigger = trigger
        self.unit = unit
        self.tick = tick
        self.pending = None
        self.sale = None
        self.barrier = None
        self.force = False
        self.last = 0

    def open(self, t, price):
        require(
            isfinite(price)
            and price > 0
            and type(t) == int
            and t % 60 == 0
            and t >= self.last
        )
        if self.pending is not None:
            require(self.sale is None)
            kind, stamp = self.pending
            self.sale = Fill(kind, stamp, t, price)
            self.pending = None

    def observe(self, stamp, close, paid, reserve):
        require(
            type(stamp) == int
            and stamp % 60 == 0
            and stamp > self.last
            and isfinite(close)
            and close > 0
            and isfinite(paid)
            and isfinite(reserve)
            and reserve >= 0
        )
        self.last = stamp
        d = self.d
        gain = d * (close - self.entry)
        if not self.sale:
            require(not self.pending)
            # Accrued receipts cannot justify arming a hedge.
            need = (
                PRESSURE * (1.5 * self.entry + 0.5 * close)
                + CUSHION * self.trigger
                + max(0.0, paid)
                + reserve
            )
            if self.mode in ("collect", "patient", "dual") and 0.5 * gain >= need:
                self.pending = ("profit", stamp)
            elif (
                self.mode in ("cut", "dual")
                and d * (close - self.trigger) < 0
                and gain - 0.0014 * (self.entry + close) - paid <= -0.5 * self.unit
            ):
                self.pending = ("loss", stamp)
            return
        if self.mode == "patient":
            return
        # Preserve the positive first-half cash contribution on the entire initial
        # quantity after double-sided costs. For a loss sale wait for net recovery.
        part = 0.5 * (
            d * (self.sale.price - self.entry)
            - PRESSURE * (self.sale.price + self.entry)
        )
        floor = max(0.0, part) if self.sale.kind == "profit" else 0.0
        need = 2 * (floor - part + max(0.0, paid) + reserve) + CUSHION * self.trigger
        proposal = grid(
            (self.entry * (1 + d * PRESSURE) + d * need) / (1 - d * PRESSURE),
            self.tick,
            d,
        )
        through = d * (proposal - close) >= 0
        if self.sale.kind == "loss" and self.barrier is None and through:
            return
        self.barrier = (
            proposal if self.barrier is None else ratchet(d, self.barrier, proposal)
        )
        self.force = d * (self.barrier - close) >= 0


def exit_at(d, opening, adverse, stop, force, reference):
    """Inputs are events in the current minute. An intrabar stop wins a target tie."""
    if reference and reference[0] in (
        "gap_stop",
        "time",
        "crossed_guard",
        "gap_target",
    ):
        return reference
    if force:
        return ("crossed_guard", opening)
    if stop is not None:
        if d * (opening - stop) <= 0:
            return ("gap_stop", opening)
        if d * (adverse - stop) <= 0:
            if reference and reference[0] == "stop":
                return ("stop", ratchet(d, stop, reference[1]))
            return ("stop", stop)
    return reference


def apply(p, ref, a, f, tick, mode, *, owner):
    if owner != "system" or mode not in RULES:
        raise ValueError("offline system transitions only")
    require(
        p.key == ref["key"] and ref["entry_time"] >= p.end and p.side == ref["side"]
    )
    if mode == "staged":
        return ref
    d = p.side
    start = ref["entry_time"]
    entry = ref["entry"]
    flow = Scale(mode, d, entry, p.entry, ref["unit"], tick, owner=owner)
    i = a[:, 0].searchsorted(start)
    rate = {int(t): float(v) for t, v in f}
    paid = peak = zero = 0
    prior = ref["first"] or ref["trim"]
    last = start - 60
    for stamp, o, h, l, c, v in a[i:]:
        t = int(stamp)
        require(t == last + 60 and t + 60 <= ref["exit_end"])
        last = t
        if t > start:
            paid += d * rate.get(t, 0.0) * o * (0.5 if flow.sale else 1.0)
        if v <= 0:
            zero += 1
            continue
        # The old program acts only at the stamp of its transaction. No decision
        # below receives the final net, future price, future peak or exit timestamp.
        reference = (
            (ref["reason"], ref["final_px"]) if t + 60 == ref["exit_end"] else None
        )
        if flow.sale is None:
            if reference and reference[0] in (
                "gap_stop",
                "time",
                "crossed_guard",
                "gap_target",
            ):
                return ref
            if not flow.pending and (t == prior or reference):
                return ref
        flow.open(t, float(o))
        final = exit_at(d, o, l if d == 1 else h, flow.barrier, flow.force, reference)
        if final:
            why, px = final
            break
        left = 0.5 if flow.sale else 1.0
        marked = (1 - left) * (flow.sale.price if flow.sale else 0.0) + left * c
        peak = max(peak, d * (marked - entry) - 0.0007 * (marked + entry) - paid)
        flow.observe(
            t + 60, float(c), paid, left * p.entry * debit_rate(rate, t + 60, d)
        )
    else:
        raise ValueError("incomplete path")
    sale = flow.sale
    require(sale and start < sale.at <= t and sale.signal <= sale.at)
    avg = 0.5 * (sale.price + px)
    gross = d * (avg - entry)
    cost = 0.0007 * (entry + avg)
    net = gross - cost - paid
    unit = ref["unit"]
    profit = sale.kind == "profit"
    stop = (
        px
        if why == "stop"
        else ratchet(d, p.stop, flow.barrier if flow.barrier is not None else p.stop)
    )
    if reference and why not in ("stop", "crossed_guard"):
        stop = ratchet(d, stop, ref["stop"])
    require(d * (stop - p.stop) >= 0)
    # Recompute modified cash terms; never expose reference-path excursion fields.
    keep = (
        "key",
        "symbol",
        "market",
        "signal",
        "setup",
        "side",
        "entry_time",
        "entry",
        "initial_stop",
        "target",
        "unit",
        "family",
        "reserved",
        "fresh",
        "turnover",
    )
    return dict(
        {k: ref[k] for k in keep},
        overlay=mode,
        first=sale.at if profit else 0,
        half=sale.price if profit else p.partial,
        trim=0 if profit else sale.at,
        trim_px=0.0 if profit else sale.price,
        stop=stop,
        exit_end=t + 60,
        final_px=float(px),
        reason=why,
        missing=0,
        zero=zero,
        early=sale.kind,
        decision=sale.signal,
        gross_r=float(gross / unit),
        cost_r=float(cost / unit),
        carry_r=float(paid / unit),
        net_r=float(net / unit),
        stress_r=float((net - cost) / unit),
        peak_r=float(peak / unit),
        red=int(peak > 0 and net < 0),
    )
