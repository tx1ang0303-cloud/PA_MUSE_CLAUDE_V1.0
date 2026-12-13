"""Rebuild the price signals, stressed cash limits and two separate funding ledgers."""

from decimal import Decimal
from math import ceil, floor

import numpy as np

from follow73_audit import test_phase
from retain76_audit import observe
from retain76_trade import Policy, Retain
from verify_minute import require
from wave71_audit import close, ledger


def ticked(v, tick, d):
    steps = v / tick
    return round(tick * (ceil(steps - 1e-7) if d > 0 else floor(steps + 1e-7)), 12)


def carry(a, f, start, end, part, d, qty):
    amount = 0.0
    for t, r in f[
        f[:, 0].searchsorted(start, side="right") : f[:, 0].searchsorted(end)
    ]:
        k = a[:, 0].searchsorted(t) - 1
        while a[k, 5] <= 0:
            k -= 1
        require(a[k, 0] >= start)
        amount += d * qty * r * a[k, 4] * (0.5 if part and part <= t else 1.0)
    return amount


def shadow(z, p, data, tick, kw, rates):
    """Obtain only the legacy path. No scale-in or alternative sale logic."""
    a, _ = data
    start, end = int(z["start"]), int(z["end"])
    w = kw.get("bar", 900)
    core = Retain(
        p,
        Policy(policy="guard", **kw),
        tick,
        tuple(float(z[k]) for k in ("lots", "u", "risk", "nominal")),
    )
    i = a[:, 0].searchsorted(start)
    stops = {}
    for t in range(start, end, w):
        stops[t] = core.stop
        yes = i < len(a) and a[i, 0] == t
        core.step(t, a[i] if yes else None, rates.get(t, 0.0), t + w == end)
        i += int(yes)
        if core.tag:
            require(t + w == end)
    close(core.cash, float(z["core_net"]))
    close(core.stop, float(z["floor"]))
    require(core.end == end)
    return stops


def read_signal(z, a, tick, w):
    d = int(z["side"])
    part, end, due = [int(z[k]) for k in ("part", "end", "due")]
    if due:
        end = min(end, due)
    start = ((part + 899) // 900) * 900
    paid = float(z["partial"])
    prior = None
    pull = False
    for t in range(start + 900, end, 900):
        i, j = a[:, 0].searchsorted([t - 900, t])
        b = a[i:j]
        if (j - i) * w != 900 or not np.all(b[:, 5] > 0):
            prior = None
            pull = False
            continue
        h = max(d * b[:, 2 if d > 0 else 3])
        l = min(d * b[:, 3 if d > 0 else 2])
        o, c = d * b[0, 1], d * b[-1, 4]
        if prior is not None:
            top, low, cl = prior
            allowed = z["arm"].endswith("fast") or (pull and c > top)
            if c > o and c >= 0.5 * (h + l) and c >= d * paid and allowed:
                level = ticked(d * (min(l, low) - tick), tick, -d)
                return t, level, d * c
            pull = pull or c < cl or l < low
        prior = h, l, c
    return 0, 0.0, 0.0


def audit(z, p, spec, data, mode, kw, rates, cache, shared=False):
    orig = dict(z)
    for name in (
        "trim",
        "part",
        "partial",
        "gross",
        "fees",
        "funding",
        "net",
        "peak",
        "back",
        "flip",
    ):
        orig[name] = z["core_" + name]
    ledger(orig, spec, data, mode)
    test_phase(dict(orig, arm="extend"), data, mode)
    observe(orig, data, mode)
    a, f = data
    d, start, end, part, be, signal, opened, exited = [
        int(z[k])
        for k in (
            "side",
            "start",
            "end",
            "part",
            "be",
            "add_signal",
            "add_opened",
            "add_exited",
        )
    ]
    e, u, paid, x, price, out, qty = [
        float(z[k])
        for k in ("fill", "u", "partial", "exit", "add_price", "add_out", "add_units")
    ]
    tick = float(spec["tickSz"])
    fee = 0.0019 if "stress" in mode else 0.0014
    slip = 0.0005 if "stress" in mode else 0.0
    w = kw.get("bar", 900)
    first = z["arm"].startswith("one") and be and orig["trim"] != "defense"
    if first:
        require(part == be and z["trim"] == "first")
        close(paid, ticked(e + d * abs(e - float(z["stop"])), tick, d))
        j = a[:, 0].searchsorted(part - w)
        require(a[j, 0] == part - w and d * (a[j, 2 if d == 1 else 3] - paid) >= -1e-9)
    else:
        require(z["trim"] == orig["trim"] and part == int(orig["part"]))
    expected = (0, 0.0, 0.0)
    if "_" in z["arm"] and z["trim"] in ("first", "take"):
        pair = (p.s, start, end, part, paid, int(z["due"]), z["arm"].split("_")[1])
        if pair not in cache:
            cache[pair] = read_signal(z, a, tick, w)
        expected = cache[pair]
    stamp, edge, cl = expected
    require(stamp == signal)
    g = u * d * ((x + paid) * 0.5 - e) if part else u * d * (x - e)
    cost = u * fee * ((x + paid) * 0.5 + e) if part else u * fee * (x + e)
    due = carry(a, f, start, end, part, d, u)
    close(g - cost - due - float(z["core_net"]), float(z["early_net"]))
    if not signal:
        require(not (opened or exited) and z["add_status"] == "none")
    else:
        key = (p.s, start, end, u, mode)
        if key not in cache:
            cache[key] = shadow(z, p, data, tick, kw, rates)
        stops = cache[key]
        line = stops[signal] if shared else d * max(d * edge, d * stops[signal])
        close(cl, float(z["add_quote"]))
        close(line, float(z["add_line"]))
        before = carry(a, f, start, signal, part, d, u)
        bank = (d * (paid - e) - 0.0019 * (paid + 2 * e)) * u * 0.5 - before
        close(bank, float(z["add_bank"]))
        if qty:
            l = Decimal(z["add_lots"])
            require(
                l % Decimal(str(spec["lotSz"])) == 0
                and Decimal(str(spec["minSz"])) <= l <= Decimal(z["lots"]) / 2
            )
            close(qty, float(l) * float(spec["ctVal"]))
            cap = ticked(cl * (1 + d * 0.0005) ** 2, tick, d)
            close(cap, float(z["add_limit"]))
            test_limits(z, cap, stops[signal], bank, False)
        if opened:
            require(
                opened == signal
                and part < opened < exited <= end
                and z["add_status"] == "filled"
                and qty > 0
            )
            j = a[:, 0].searchsorted(opened)
            o = a[j, 1]
            require(
                a[j, 0] == opened
                and a[j, 5] > 0
                and d * (o - line) > 0
                and d * (o - paid) >= 0
                and d * (o - cl) <= 0.0005 * cl + 1e-10
            )
            close(ticked(o * (1 + d * 0.0005), tick, d), price)
            require(d * (price - float(z["add_limit"])) <= 1e-9)
            after = carry(a, f, start, opened + 1, part, d, u)
            test_limits(z, price, stops[opened], bank + before - after, True)
            close(u * 0.5 * e + qty * price, float(z["add_exposure_used"]))
            base = float(z["add_base"])
            require(
                float(z["add_reserved"]) <= 0.0125 * base + 1e-8
                and float(z["add_exposure"]) <= 0.9 * base + 1e-8
                and float(z["risk"]) <= 0.0025 * base + 1e-8
            )
            for b in a[j : a[:, 0].searchsorted(end)]:
                if b[5] <= 0:
                    continue
                t = int(b[0])
                trigger = d * max(d * stops[t], d * line)
                if (int(z["due"]) and t >= int(z["due"])) or d * (b[1] - trigger) <= 0:
                    reason, px, dt = "open", b[1] * (1 - d * slip), t + w
                    break
                if d * (b[3 if d == 1 else 2] - trigger) <= 0:
                    reason, px, dt = "line", trigger * (1 - d * slip), t + w
                    break
            else:
                reason, px, dt = "runner", x, end
            require(z["add_why"] == reason and exited == dt)
            close(px, out)
            funding = carry(a, f, opened, exited, 0, d, qty)
            close(funding, float(z["add_carry"]))
            g += d * qty * (out - price)
            cost += fee * qty * (price + out)
            due += funding
            close(
                d * qty * (out - price) - fee * qty * (price + out) - funding,
                float(z["add_net"]),
            )
        else:
            require(
                not exited and z["add_status"] not in ("filled", "proposed", "none")
            )
    if not opened:
        close(float(z["add_net"]), 0)
    for label, value in (
        ("gross", g),
        ("fees", cost),
        ("funding", due),
        ("net", g - cost - due),
    ):
        close(float(z[label]), value)
    peak = float(z["peak"])
    require(peak >= max(0, float(z["net"])) - 1e-9)
    close(float(z["back"]), peak - float(z["net"]) if peak > 0 else 0.0)


def test_limits(z, price, stop, bank, filled):
    d = int(z["side"])
    u, e, line, qty = [float(z[k]) for k in ("u", "fill", "add_line", "add_units")]

    def exit_after_gap(x, level):
        return (level - d * 0.02 * x) * (1 - d * 0.0005)

    a = exit_after_gap(price, line)
    b = exit_after_gap(e, stop)
    leg = qty * (d * (a - price) - 0.0019 * (a + price) - 0.001 * price)
    left = bank + u / 2 * (d * (b - e) - 0.0019 * b - 0.001 * e) + leg
    require(
        min(a, b, bank) > 0
        and -leg <= min(bank / 2, float(z["risk"])) + 1e-8
        and left >= bank / 2 - 1e-8
    )
    require(qty * price + u * 0.5 * e <= float(z["nominal"]) + 1e-8)
    if filled:
        close(float(z["add_actual_bank"]), bank)
        close(float(z["add_adverse"]), left)
    else:
        close(float(z["add_shocked"]), -leg)
        close(float(z["add_residual"]), left)
