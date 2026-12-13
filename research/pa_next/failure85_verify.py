"""Reconstruct events from prefixes and verify fill/exit clocks, position size and cash."""

from channel82_expiry import verify_exit
from early83_verify import ticked
from failure85_signal import DEFENSE, Q
from verify_minute import require
from wave71_audit import close, orders
from wave71_rank import midnight


def inspect(p, z, a):
    d = p.side
    level = d * p.level
    u, v = (2, 3) if d > 0 else (3, 2)
    i, j = a[:, 0].searchsorted([p.t, z.t])
    block = a[i:j]
    require(len(block) * Q == z.t - p.t and z.t <= p.t + 64 * Q)
    first = next(
        n for n, t in enumerate(block) if t[5] > 0 and d * (t[u] - p.entry) >= 0
    )
    b = block[first:]
    require(
        first < 32
        and 2 <= len(b) <= 33
        and z.start == b[0, 0]
        and min(b[:, 5]) > 0
        and d * (b[0, 1] - p.entry) <= p.entry * 0.0005 + 1e-12
    )
    require(all(t[5] <= 0 or d * (t[v] - p.stop) > 0 for t in block))
    cap = max(d * b[:, u])
    close(d * z.extreme, cap)
    require(cap < 2 * max(d * p.entry, d * b[0, 1]) - d * p.stop)
    close(z.closing, b[-1, 4])
    close(z.low, b[-1, v])
    last = max([0] + [k for k in range(1, len(b)) if d * b[k, 4] >= level])
    episode = b[last + 1 :]
    require(
        len(episode) > 0 and episode[0, 0] + Q == z.inside and d * z.closing < level
    )
    if z.kind == "inside":
        require(
            len(episode) == 1
            and z.retest == 0
            and all(d * t[4] >= level for t in b[1:-1])
        )
        return
    idx = next(k for k in range(1, len(episode)) if d * episode[k, u] >= level)
    require(z.retest == episode[idx, 0] + Q)
    if z.kind == "exit":
        require(z.t == z.retest)
    else:
        require(
            z.kind == "confirm"
            and z.t > z.retest
            and d * z.closing < min(d * episode[-1, 1], min(d * episode[:-1, v]))
        )


def reversal(p, z, parent, step):
    require(
        p.side == -parent.side
        and p.source == z.kind
        and p.drive == midnight(p.t)
        and p.t == z.t
    )
    d = p.side
    trigger = ticked(z.low, step, d) + step * d
    stop = ticked(z.extreme, step, -d) - step * d
    close(p.entry, trigger)
    close(p.stop, d * min(d * stop, d * ticked(p.entry * (1 - d * 0.012), step, -d)))
    require(p.R >= 0.012 * p.entry - 1e-9)
    close(p.score, parent.score)


def account_actions(r, ps, data, kw, lookup):
    v = r["arm"]
    trigger = int(r["alert"])
    order = int(r["intervene"])
    if not trigger:
        require(not order and not r["why"])
        return
    require(v in DEFENSE)
    s = r["s"]
    t = int(r["t"])
    z = lookup[s, t, trigger]
    d = int(r["side"])
    start = int(r["start"])
    end = int(r["end"])
    step = kw.get("bar", 900)
    require(start < z.inside - Q and trigger < end)
    e = float(r["fill"])
    a, f = data[s]
    i, j = a[:, 0].searchsorted([start, trigger])
    observed = a[i:j]
    valid = observed[observed[:, 5] > 0]
    c = valid[-1, 4]
    close(c, z.closing)
    carry = 0
    l, h = f[:, 0].searchsorted([start + 1, trigger])
    for stamp, rate in f[l:h]:
        j = valid[:, 0].searchsorted(stamp) - 1
        require(j >= 0)
        carry += rate * d * valid[j, 4]
    require(d * (c - e) - (e + c) * kw.get("fee", 14) * 0.0001 - carry < 0)
    for field in ("part", "be", "tp"):
        ts = int(r[field])
        require(not ts or ts > (order or trigger))
    if not order:
        require(v == "wait")
        return
    require(trigger <= order < end)
    if v == "wait":
        require(order > trigger)
        j, k = a[:, 0].searchsorted([trigger, order])
        for bar in a[j:k]:
            u = bar[0] + step
            if u % Q or bar[5] <= 0:
                continue
            kind = (
                "recovered"
                if d * (bar[4] - ps[s, t].level) >= 0
                else "broke"
                if d * (bar[4] - z.low) < 0
                else "timeout"
                if u >= trigger + 4 * Q
                else ""
            )
            if kind:
                require(u == order and r["why"] == kind)
                break
        else:
            raise ValueError("no wait confirmation")
    else:
        require(trigger == order and r["why"] == z.kind)
    j, k = a[:, 0].searchsorted([order, end])
    hit = next((x for x in a[j:k] if x[5] > 0), None)
    if hit is None:
        require(r["tag"] == "mark")
        return
    price = hit[1] * (1 - d * kw.get("slip", 0) * 0.0001)
    gap = d * (hit[1] - float(r["stop"])) <= 0
    if v == "half" and not gap:
        require(int(r["part"]) == hit[0] + step and r["trim"] == "defense")
        close(price, float(r["partial"]))
    else:
        require(end == hit[0] + step and r["tag"] == ("gap_stop" if gap else "crossed"))
        close(price, float(r["exit"]))


def verify_account(book, z, events, plans, specs, data, mode, kw, hi, alerts):
    require(
        int(book["fills"]) == len(z)
        and int(book["candidates"])
        == sum(p.t + kw.get("delay", 0) < hi for p in plans.values())
    )
    require(int(book["names"]) == len(data))
    orders(events, len(z))
    for event in events:
        i = (event["s"], int(event["decision"]))
        p = plans[i]
        t = int(event["t"])
        if event["action"] == "pending":
            require(t == p.t + kw.get("delay", 0))
            close(float(event["score"]), p.score)
        if event["action"] == "expiry":
            require(t == p.t + p.ttl)
    for row in z:
        s = row["s"]
        p = plans[s, int(row["t"])]
        x = specs[s]
        close(p.entry, float(row["entry"]))
        close(p.stop, float(row["stop"]))
        require(
            p.t + kw.get("delay", 0) <= int(row["start"]) < p.t + p.ttl
            and int(row["end"]) <= hi
        )
        require(p.drive == int(row["drive"]) and p.hours == int(row["hours"]))
        require(row["source"] == p.source and p.origin == int(row["origin"]))
        account_actions(row, plans, data, kw, alerts)
        r = dict(row)
        for field in ("touch", "extended", "end"):
            r[field] = int(r[field])
        r["exit"] = float(r["exit"])
        verify_exit(
            r,
            p,
            data[s],
            float(x["tickSz"]),
            p.flag and book["arm"] != "guard",
            mode,
            kw,
            hi,
            x,
        )
    for field in ("net", "gross", "funding", "back"):
        close(float(book[field]), sum(float(r[field]) for r in z))
    close(float(book["net"]), float(book["before"]) + float(book["after"]))
