"""Reconstruct formation geometry, legacy comparisons and matched selection diagnostics."""

from collections import defaultdict
from decimal import Decimal as D
from math import fsum
from statistics import median

import numpy as np

from compare import loadcsv
from opening_review import verify_signal
from pair_audit import audit_pair
from probe_archive import BOUND, LEFT, previous_sessions
from slice_review import check_path
from verify_minute import require, same


def audit_signal(z, p, r, edge):
    require(
        z.shape == (15, 6) and all(z[i, 0] == p.end - (15 - i) * 60 for i in range(15))
    )
    d = p.side
    valid = int(not any(v <= 0 for v in z[:, 5]))
    same(r["valid"], valid)
    o, h, l, c = [
        [d * D(str(x)) for x in a]
        for a in (z[:, 1], z[:, 2 if d == 1 else 3], z[:, 3 if d == 1 else 2], z[:, 4])
    ]
    touches = [j for j in range(15) if l[j] <= d * D(str(edge))]
    touch = touches[0] if touches and valid else -1
    same(r["touch"], touch)
    bull = [j for j in range(1, 15) if h[j - 1] < h[j] and o[j] < c[j]]
    first = (
        [j for j in bull if j > touch]
        if touch >= 0 and c[-1] > d * D(str(edge))
        else []
    )
    one = first[0] if first else -1
    same(r["one"], one)
    if not first:
        require(all(int(r[k]) == -1 for k in ("low", "dip", "two", "break_at")))
        require(not any(int(r[k]) for k in ("second", "breakout", "both")))
        return
    low = min(range(touch, one + 1), key=l.__getitem__)
    resistance = max([h[j] for j in range(low + 1) if low - j < 3])
    broken = [j for j in range(low + 1, 15) if c[j] > resistance]
    pull = [j for j in range(one + 1, 15) if c[j] < c[j - 1] and l[j] < l[j - 1]]
    dip = pull[0] if pull else -1
    resumes = (
        [j for j in bull if j > dip and c[j] - l[j] >= h[j] - c[j]] if pull else []
    )
    two = resumes[0] if resumes else -1
    higher = int(bool(resumes) and all(y >= l[low] for y in l[one + 1 : two + 1]))
    held = int(bool(resumes) and all(c[-1] > y for y in h[dip:two]))
    breakout = int(c[-1] > resistance and low < 14)
    for x, k in (
        (low, "low"),
        (dip, "dip"),
        (two, "two"),
        (higher, "higher"),
        (held, "held"),
        (d * resistance, "prior"),
        (broken[0] if broken else -1, "break_at"),
        (breakout, "breakout"),
        (higher * held, "second"),
        (breakout * higher * held, "both"),
    ):
        same(x, r[k])


def check_early(src, prior, tape, db, bank):
    dates = list(previous_sessions())
    records = loadcsv(prior / "rank.csv")
    rank = {(int(x["session"]), x["symbol"]): x for x in records}
    require(len(rank) == len(records))
    values = defaultdict(dict)
    with np.load(src / "sessions.npz") as z:
        for s in z.files:
            m = z[s]
            for i, (a, b) in enumerate(dates):
                day = m[slice(*m[:, 0].searchsorted([a, b]))]
                if len(day) and sum(day[:, 5]) > 0 and max(day[:, 2]) > min(day[:, 3]):
                    values[s][i] = (
                        sum(day[:, 5]),
                        (max(day[:, 2]) - min(day[:, 3])) / day[0, 1],
                    )
        for x in loadcsv(prior / "signals.csv"):
            verify_signal(
                x,
                z[x["symbol"]],
                tape.meta[x["symbol"]]["tickSz"],
                dict(dates)[int(x["session"])],
            )
            stamp = int(x["end"])
            require(stamp + 259260 <= next(y for y in BOUND if y > stamp))
    count = 0
    for i, (t, _) in enumerate(dates):
        if t < LEFT:
            continue
        past = range(i - 10, i)
        leaders = sorted(
            (-sum(v[j][0] for j in past), s)
            for s, v in values.items()
            if all(j in v for j in past)
        )
        for n, (vol, s) in enumerate(leaders[:24], 1):
            r = rank[t, s]
            same(r["prior"], -vol)
            same(r["rank"], n)
            same(r["normal"], median(values[s][j][1] for j in past))
            count += 1
    require(count == len(rank))
    with np.load(src / "offsets.npz") as z:
        times = {s: z[s] for s in z.files}
    hits = []
    for k, e in bank["union"].items():
        p = db.plans[k]
        a, f = tape.prices("range", p.symbol)
        lag = times[p.symbol]
        require(
            np.array_equal(lag[:, 0], f[:, 0])
            and np.all((lag[:, 1] >= 0) & (lag[:, 1] < 60))
        )
        check_path(e, e, p, tape, "union")
        check_path(bank["sync"][k], e, p, tape, "slice_sync")
        audit_pair(
            p,
            bank["pair_floor"][k],
            a,
            f,
            float(tape.meta[p.symbol]["tickSz"]),
            "pair_floor",
        )
        for arm in bank:
            leg = bank[arm][k]
            for ts, delay in lag[
                (lag[:, 1] > 0)
                & (lag[:, 0] >= leg["entry_time"])
                & (lag[:, 0] < leg["exit_end"])
            ]:
                hits.append(
                    {
                        "key": k,
                        "variant": arm,
                        "minute": ts,
                        "offset": delay,
                        "entry": int(ts == leg["entry_time"]),
                        "exit": int(ts == leg["exit_end"] - 60),
                        "cut": int(ts in (leg["trim"], leg["first"])),
                    }
                )
    return hits


def benchmark(items, gate, flags, seed=52):
    """10k matched draws. One item's value is always fixed before resampling."""
    rng = np.random.default_rng(seed)
    cluster = defaultdict(list)
    require(len(items) == len({k for k, _ in items}))
    for k, x in sorted(items):
        z = flags[k]
        cluster[z["market"], int(z["side"]), z["family"]].append(
            (float(x), int(z[gate]))
        )
    sample = np.zeros(10000)
    retained = movable = 0
    for pairs in cluster.values():
        val, keep = map(np.array, zip(*pairs, strict=True))
        n = sum(keep)
        retained += n
        if n == len(pairs):
            sample += fsum(val)
        elif n:
            movable += n
            u = rng.random((len(sample), len(pairs)))
            indexes = np.argpartition(u, n - 1, axis=1)[:, :n]
            sample += val[indexes].sum(1)
    actual = fsum(x for k, x in items if int(flags[k][gate]))
    return {
        "n": len(items),
        "kept": retained,
        "movable": movable,
        "net": actual,
        "total": fsum(x for _, x in items),
        "typical": float(np.median(sample)),
        "lower": float(np.quantile(sample, 0.025)),
        "upper": float(np.quantile(sample, 0.975)),
        "at_least": float(np.mean(sample >= actual - 1e-9)),
    }
