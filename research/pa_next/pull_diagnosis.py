"""Ex-post path attribution only. No lookahead input to any strategy."""

from verify_minute import require, same


def opportunity(x, tape):
    """Value the original quantity at each close or favorable extreme, conditional on earlier trims."""
    a, f = tape.prices("range", x["symbol"])
    start, end = int(x["entry_time"]), int(x["exit_end"])
    b = a[slice(*a[:, 0].searchsorted([start, end]))]
    unit = float(x["units"])
    e = float(x["entry"])
    fee = int(x["fee"]) / 10000
    d = int(x["side"])
    amount = unit
    balance = -fee * e * amount
    sale = int(x["first"]) or int(x["trim"])
    sale_price = float(x["half"] if int(x["first"]) else x["trim_px"])
    carry = {int(t): r for t, r in f[slice(*f[:, 0].searchsorted([start + 1, end]))]}
    peak = 0.0
    favorable = interior = positive = raw = 0
    best = None
    for t, op, hi, lo, c, v in b:
        balance -= amount * op * d * carry.get(int(t), 0.0)
        if t == sale:
            amount = unit / 2
            balance += amount * (d * (sale_price - e) - fee * sale_price)
        last = t == end - 60
        close = float(x["final_px"]) if last else c
        mark = balance + amount * (d * (close - e) - fee * close)
        peak = max(peak, mark)
        if v <= 0:
            continue
        if not last and mark > 1e-8 and not positive:
            positive = int(t) + 60
        if not last and d * (c - e) > 0 and not raw:
            raw = int(t) + 60
        px = hi if d > 0 else lo
        candidate = balance + amount * (d * (px - e) - fee * px)
        best = candidate if best is None else max(best, candidate)
        if candidate > 1e-8:
            if not favorable:
                favorable = int(t)
            if start < t < end - 60 and t != sale and not interior:
                interior = int(t)
    same(peak, x["peak"])
    same(mark, x["net"])
    require(best is not None)
    status = "winner" if mark > 0 else "green" if peak > 1e-8 else "never_green"
    return {
        "key": x["key"],
        "symbol": x["symbol"],
        "market": x["market"],
        "status": status,
        "start": start,
        "end": end,
        "qty": x["qty"],
        "net": mark,
        "peak": peak,
        "first_positive": positive,
        "first_gross": raw,
        "best_extreme": best,
        "first_extreme": favorable,
        "interior": interior,
        "trim": int(x["trim"]),
        "first": int(x["first"]),
    }


def paired(rows, now, events, tape):
    for k, r in rows.items():
        data = opportunity(r, tape)
        event = events[k]
        actual = now.get(k)
        t = event["exit_end"] - 60
        if actual:
            same(actual["entry_time"], r["entry_time"])
            same(actual["entry"], r["entry"])
        if event["reason"] == "gap_stop":
            a, _ = tape.prices("range", r["symbol"])
            q = a[a[:, 0].searchsorted(t)]
            same(event["final_px"], q[1])
            require(q[5] > 0 and event["side"] * (q[1] - event["stop"]) <= 0)
        yield dict(
            **data,
            fast_net=float(actual["net"]) if actual else None,
            fast_peak=float(actual["peak"]) if actual else None,
            fast_qty=actual["qty"] if actual else None,
            fast_exit=t,
            fast_price=event["final_px"],
            fast_stop=event["stop"],
            fast_lock=event["lock"],
            fast_reason=event["reason"],
        )
