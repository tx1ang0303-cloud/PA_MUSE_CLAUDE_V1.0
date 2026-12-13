"""Checks independent of the pivot tracker and admission bookkeeping."""

import json
from collections import defaultdict

from verify_minute import require
from wave71_audit import close


def eligibility(u, arm, shadow):
    base = u.choose("veto") if arm in ("veto", "busy", "queue", "permit") else u.parents
    for p in base:
        reason = shadow.get((p.s, p.t), "delayed")
        if arm == "busy" and reason == "held":
            continue
        if arm == "queue" and reason in ("full", "priority"):
            continue
        if arm in ("permit", "gated") and reason != "pending":
            continue
        yield p


def checked_decisions(seq, orders, ps, kw, data, hi):
    wait = kw.get("delay", 0)
    requested = []
    for p in sorted(ps.values(), key=lambda p: (p.t, -p.score, p.s)):
        if p.t + wait >= hi:
            continue
        if wait:
            a = data[p.s][0]
            i = a[:, 0].searchsorted(p.t)
            if i == len(a) or a[i, 0] != p.t:
                continue
            if a[i, 5] > 0 and (
                a[i, 2] >= p.entry or a[i, 3] <= p.stop
                if p.side == 1
                else a[i, 3] <= p.entry or a[i, 2] >= p.stop
            ):
                continue
        requested.append((p.s, p.t))
    require([(v["s"], int(v["t"])) for v in seq] == requested)
    before = defaultdict(list)
    incoming = defaultdict(list)
    batch = defaultdict(list)
    fills = defaultdict(list)
    for row in orders:
        act = row["action"]
        ts = int(row["t"])
        bucket = (
            incoming
            if act in ("pending", "replace")
            else fills
            if act == "fill"
            else before
        )
        bucket[ts].append(row)
    for v in seq:
        batch[int(v["at"])].append(v)
    slots = {}
    answers = {}
    for t in sorted(set(before) | set(batch) | set(fills) | set(incoming)):
        for r in before[t]:
            require(slots.pop(r["s"])[0] == r["decision"])
        events = iter(incoming[t])
        for v in batch[t]:
            symbol = v["s"]
            code = v["verdict"]
            i = symbol, int(v["t"])
            answers[i] = code
            score = ps[i].score
            require(t == i[1] + wait and len(slots) == int(v["slots_before"]))
            close(float(v["score"]), score)
            pending = [(k[1], s) for s, k in slots.items() if not k[2]]
            require(int(v["opened"]) == len(slots) - len(pending))
            require(v["lowest"] == ("" if not pending else str(min(pending)[0])))
            old = slots.get(symbol)
            require(v["same"] == (old[0] if old else "0"))
            if code == "paused":
                continue
            if old and old[2]:
                require(code == "held")
                continue
            if not old and len(slots) == 5 and not pending:
                require(code == "full")
                continue
            remove = symbol if old else min(pending)[1] if len(slots) == 5 else None
            if remove and slots[remove][1] >= score:
                require(code == "priority")
                continue
            require(code in ("budget", "pending"))
            if code == "budget":
                continue
            if remove:
                cancel = next(events)
                require(cancel["s"] == remove and cancel["action"] == "replace")
                slots.pop(remove)
            order = next(events)
            require(
                order["s"] == symbol
                and order["action"] == "pending"
                and order["decision"] == v["t"]
            )
            slots[symbol] = (v["t"], score, False)
        require(next(events, None) is None)
        for r in fills[t]:
            dec, score, opened = slots[r["s"]]
            require(dec == r["decision"] and not opened)
            slots[r["s"]] = (dec, score, True)
    require(not slots)
    return answers


def audit_stops(z, bars, tick, kw):
    moves = json.loads(z["moves"])
    if not moves:
        return 0
    arm = z["arm"]
    require(arm in ("first", "tail", "swing", "hour", "wick", "gated"))
    a, f = bars
    d = int(z["side"])
    start, end, be, tp, part = (int(z[k]) for k in ("start", "end", "be", "tp", "part"))
    require(be and z["trim"] != "defense")
    width = 3600 if arm == "hour" else 900
    step = kw.get("bar", 900)
    side_high, side_low = (2, 3) if d == 1 else (3, 2)
    peak = []
    stamps = {m[0]: m for m in moves}
    require(len(stamps) == len(moves))
    prev = float(z["stop"])
    for now in range((start // width + 2) * width, end, width):
        i, j = a[:, 0].searchsorted([now - width, now])
        b = a[i:j]
        if len(b) != width // step or b[-1, 5] <= 0:
            peak = []
            continue
        real = b[b[:, 5] > 0]
        top, low = max(d * real[:, side_high]), min(d * real[:, side_low])
        if now in stamps:
            _, ref, pull, before, stop, wanted, stage = stamps.pop(now)
            require(now >= be and stage == int(0 < tp <= now))
            require((arm != "first" or not stage) and (arm != "tail" or stage))
            require(
                d * (before - prev) >= -1e-9
                and d * (stop - before) > 0
                and d * (b[-1, 4] - stop) >= tick * 0.999999
            )
            idx = max(range(len(peak)), key=lambda k: peak[k][1])
            require(
                peak[idx][0] == ref
                and top > peak[idx][1]
                and (arm == "wick" or d * b[-1, 4] > peak[idx][1])
            )
            swing = min(peak[idx + 1 :], key=lambda k: k[2])
            require(
                swing[0] == pull
                and any(peak[k][2] < peak[k - 1][2] for k in range(idx + 1, len(peak)))
            )
            close(d * stop, swing[2] - tick)
            close(stop / tick, round(stop / tick))
            u = float(z["u"])
            effective = stop * (1 - d * kw.get("slip", 0) / 10000)
            if part and part <= now:
                effective = (effective + float(z["partial"])) / 2
            paid = 0.0
            for t, rate in f[
                f[:, 0].searchsorted(start, side="right") : f[:, 0].searchsorted(now)
            ]:
                k = a[:, 0].searchsorted(t) - 1
                while a[k, 5] <= 0:
                    k -= 1
                paid += rate * d * a[k, 4] * (0.5 if part and part <= t else 1.0)
            e = float(z["fill"])
            expected = u * (
                d * (effective - e) - (effective + e) * kw.get("fee", 14) / 10000 - paid
            )
            require(expected > 0)
            close(wanted, expected)
            prev = stop
        peak.append((now, top, low))
    require(not stamps and d * (float(z["floor"]) - prev) >= 0)
    return len(moves)
