"""Independent validation using a streaming 25-bar price prefix, no future votes."""

from collections import defaultdict, deque
from dataclasses import asdict

import numpy as np

from verify_minute import require
from wave71_audit import close
from wave71_rank import DAY, FOUR


def restore(a, times):
    if not times:
        return
    first = np.flatnonzero(a[:, 0] % FOUR == 0)
    first = first[first + 15 < len(a)]
    fields = a[first[:, None] + np.arange(16)]
    active = fields[:, :, 5] > 0
    valid = (
        active.any(axis=1)
        & (np.diff(fields[:, :, 0], axis=1) == 900).all(axis=1)
        & np.isfinite(fields).all(axis=(1, 2))
    )
    v = fields[valid]
    traded = active[valid]
    high = np.where(traded, v[:, :, 2], -np.inf).max(axis=1)
    low = np.where(traded, v[:, :, 3], np.inf).min(axis=1)
    c = v[np.arange(len(v)), 15 - traded[:, ::-1].argmax(axis=1), 4]
    history = deque(maxlen=25)
    for bar, h, l, y, last_active in zip(v, high, low, c, traded[:, -1], strict=True):
        t = int(bar[-1, 0]) + 900
        history.append((t, h, l, y))
        if (
            t not in times
            or len(history) != 25
            or history[0][0] != t - 24 * FOUR
            or not last_active
        ):
            continue
        seq = list(history)
        for d in (1, -1):
            for i in range(23, 17, -1):
                level = (
                    max(b[1] for b in seq[i - 18 : i])
                    if d == 1
                    else min(b[2] for b in seq[i - 18 : i])
                )
                prior = seq[i][3]
                if prior > level if d == 1 else prior < level:
                    yield t, d, 24 - i, level, prior, y
                    break


def inspect(universe, raw, specs, rows):
    pending = {(z["s"], int(z["t"]), int(z["side"])): z for z in rows}
    require(len(pending) == len(rows) == len(universe.peers))
    ends = defaultdict(set)
    for p in universe.parents:
        ends[p.m].update([p.t, p.t - DAY])
    votes = defaultdict(list)
    for s, (a, _) in raw.items():
        if s in ("SOXS", "SOXL", "SQQQ", "TQQQ", "UVXY", "TMF", "USO"):
            continue
        m = specs[s]["market"]
        for t, d, age, level, origin, now in restore(a, ends[m]):
            r = pending.pop((s, t, d))
            require(
                int(r["age"]) == age
                and tuple(float(r[k]) for k in ("level", "close", "now"))
                == (level, origin, now)
            )
            votes[m, t, d].append((s, now, level, origin))
    require(not pending)
    return votes


def verify(p, row, index):
    require(all(row[k] == str(v) for k, v in asdict(p).items()))
    side = -p.side if p.s in ("SOXS", "SQQQ") else p.side
    off = p.s in ("TMF", "USO", "UVXY")
    require(int(row["vote_side"]) == side and bool(int(row["exempt"])) == off)
    for key, time, d in (
        ("own", p.t, side),
        ("stale", p.t - DAY, side),
        ("opposite", p.t, -side),
    ):
        bucket = [v for v in index[p.m, time, d] if v[0] != p.s and not off]
        n = len(bucket)
        lost = sum((a <= b if d > 0 else a >= b) for _, a, b, c in bucket)
        gain = sum((a > c if d > 0 else a < c) for _, a, b, c in bucket)
        state = (
            "sparse"
            if n <= 2
            else "follow"
            if gain > n / 2
            else "failed"
            if lost > n / 2
            else "mixed"
        )
        require(
            row[key] == state
            and [int(row[key + "_" + k]) for k in ("n", "held", "advanced")]
            == [n, n - lost, gain]
        )
    failed = row["own"] == "failed"
    planned = {"guard", "clock"}
    if not failed:
        planned.add("veto")
    if row["stale"] != "failed":
        planned.add("lag")
    if row["own"] == "sparse" or int(row["own_held"]) > int(row["own_n"]) / 2:
        planned.add("outside")
    if row["own"] == "follow":
        planned.add("follow")
    else:
        planned.add("uncrowded")
    if failed:
        planned.add("failed")
    if row["own"] == "sparse":
        planned.add("lead")
    if row["opposite"] != "follow":
        planned.add("rival")
        if not failed:
            planned.add("combined")
    return planned


def cash(book, z):
    from datetime import datetime, timedelta, timezone

    by = defaultdict(float)
    for r in z:
        day = (
            datetime.fromtimestamp(int(r["start"]), timezone(timedelta(hours=8)))
            .date()
            .isoformat()
        )
        by[day] += float(r["net"])
    key = min(by, key=lambda k: (-by[k], k)) if by else ""
    require(book["best_date"] == key and int(book["entry_days"]) == len(by))
    close(max(by.values(), default=0), float(book["best_value"]))
    close(sum(v for t, v in by.items() if t != key), float(book["exday"]))
    long = [r for r in z if int(r["side"]) == 1]
    require(len(long) == int(book["long_count"]))
    close(sum(float(r["net"]) for r in long), float(book["long_net"]))
    close(float(book["short_net"]) + float(book["long_net"]), float(book["net"]))
