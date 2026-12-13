"""Reconstruct attempted entries and phases from closed prefixes and the separate ledger."""

import numpy as np

from channel82_expiry import verify_exit
from early83_verify import ticked
from verify_minute import require
from wave71_audit import close, orders
from wave71_rank import FOUR, midnight


def slope(data):
    levels = {}
    # Update the 4h series one close at a time. Reset at breaks in the archive.
    for s, (a, _) in data.items():
        values = {}
        for bars in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
            starts = np.flatnonzero(bars[:, 0] % FOUR == 0)
            if not len(starts):
                continue
            part = bars[starts[0] :]
            full = part[: 16 * (len(part) // 16)].reshape(-1, 16, 6)
            z = full[:, -1].copy()
            last = np.where(full[:, :, 5] > 0, np.arange(16), 0).max(axis=1)
            z[:, 4] = full[np.arange(len(z)), last, 4]
            if len(z) < 120:
                continue
            seq = [z[0, 4]]
            for t, _, _, _, c, _ in z[1:]:
                seq.append((19 * seq[-1] + 2 * c) / 21)
                if len(seq) >= 120:
                    values[int(t) + 900] = (seq[-1], seq[-7])
        levels[s] = values
    return levels


def feature(p, a, levels, step):
    d = p.side
    require(
        p.drive == midnight(p.t)
        and p.t % 3600 == 0
        and p.rank <= p.count // 4
        and d * p.momentum > 0
    )
    avg, prior = levels[p.s][p.t // FOUR * FOUR]
    close(p.premise, avg)
    require(d * (avg - prior) > 0)
    j = a[:, 0].searchsorted(p.t)
    z = a[j - 144 : j]
    require(
        len(z) == 144
        and np.array_equal(z[:, 0], np.arange(p.t - 36 * 3600, p.t, 900))
        and min(z[-4:, 5]) > 0
    )
    h = z.reshape(36, 4, 6)
    live = h[:, :, 5] > 0
    live[:, 0] |= ~live.any(axis=1)
    high = np.where(live, d * h[:, :, 2 if d > 0 else 3], -np.inf).max(axis=1)
    low = np.where(live, d * h[:, :, 3 if d > 0 else 2], np.inf).min(axis=1)
    pole = max(high)
    i = int(np.where(high == pole)[0][-1])
    require(
        i >= 23
        and i <= 34
        and int(h[i, 0, 0]) == p.pole_time
        and p.hours == 35 - i
        and pole > d * avg
    )
    close(d * p.level, pole)
    require(min(h[i:, :, 5].sum(axis=1)) > 0)
    bits = []
    when = 0
    for k in range(i + 1, 36):
        up = high[k] > high[k - 1]
        down = low[k] < low[k - 1]
        require(not (up and down))
        if (not up and not down) or (not bits and up):
            continue
        if not bits or bits[-1] != down:
            bits.append(down)
            if up:
                when = int(h[k, 0, 0])
    require(
        bits == ([True] if p.attempt == 1 else [True, False, True])
        and when == p.recovery
    )
    require(high[-1] <= high[-2] and low[-1] < low[-2])
    e = ticked(d * high[-1], step, d) + d * step
    stop = ticked(d * min(low[i:]), step, -d) - d * step
    guarded = d * min(d * stop, d * ticked(p.entry * (1 - d * 0.012), step, -d))
    close(e, p.entry)
    close(stop, p.first_stop)
    close(guarded, p.stop)
    require(d * p.entry <= pole + step * 1e-7 and p.R >= 0.012 * p.entry - 1e-9)
    loc = (d * z[-1, 4] - low[-1]) / (high[-1] - low[-1])
    close(p.score, (p.count - p.rank) / (p.count - 1) + abs(p.momentum) + loc)
    require(p.turn == bool(d * (z[-1, 4] - z[-4, 1]) > 0 and loc >= 0.5))
    u = p.entry * (1 + 0.0005 * d)
    v = p.stop * (1 - 0.0005 * d)
    close(
        p.room,
        (pole - d * u - 0.0019 * (p.level + u)) / (d * (u - v) + 0.0019 * (u + v)),
    )


def verify_account(book, z, events, plans, specs, data, mode, kw, hi):
    require(int(book["fills"]) == len(z) and int(book["candidates"]) == len(plans))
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
        require(int(row["attempt"]) == p.attempt)
        if p.attempt:
            tape = data[s][0]
            j, k = tape[:, 0].searchsorted([int(row["start"]), int(row["end"])])
            candidates = tape[j:k]
            first = next(
                (
                    int(t[0])
                    for t in candidates
                    if t[5] > 0 and p.side * (t[2 if p.side > 0 else 3] - p.level) >= 0
                ),
                0,
            )
            require(
                first == int(row["regain"])
                and int(row["adverse"]) == int(first and float(row["net"]) < 0)
            )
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
