"""PA55. Price inputs end exactly at the decision boundary. No trade outcomes."""

from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path

import numpy as np

from fade_study import manifest as old_manifest
from prepare import aggregate
from probe_signal import flag
from room_features import check_rows
from verify_minute import require

BASE = "step_follow"
EXTRA = {
    family + "_" + policy: base
    for family, base in (("turn", "turn_only"), ("strict", "strict"))
    for policy in ("mid", "mix", "safe")
}
EXIT = {
    "split_mid": "fade_mid",
    "split_mix": "fade_mix",
    **{v: "fade_" + v.split("_")[1] for v in EXTRA},
}
NAMES = (
    BASE,
    "prior_only",
    "trend_only",
    "turn_only",
    "simple",
    "strict",
    "split",
    "wave",
    "independent",
    *EXIT,
)


def manifest():
    old_manifest()
    more = (
        Path(__file__)
        .with_name("route55_extension.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(more).hexdigest()
        == "3e26a39eded383b2c0a86010845204ee14dba14ef730e62b23ab4fa3ad0f4cf6"
    )
    raw = (
        Path(__file__)
        .with_name("route55_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "5aee3ab6ac1fac1ccb39039dd120adda957089bbf75985d6497fc65c5848665a"
    )


def scenarios():
    yield BASE, "solo"
    for name in NAMES[1:]:
        yield name, "solo"
        yield name, "bounded"


def pivots(h, l):
    seq = []
    for j in range(1, 8):
        lo = l[j] < l[j - 1] and l[j] <= l[j + 1]
        hi = h[j] > h[j - 1] and h[j] >= h[j + 1]
        if lo and hi:
            seq.clear()
            continue
        if not (lo or hi):
            continue
        side, level = (-1, l[j]) if lo else (1, h[j])
        if seq and seq[-1][0] == side:
            if side * (level - seq[-1][2]) < 0:
                continue
            seq.pop()
        seq.append((side, j, level))
    return seq[-3:]


def context(prior, minutes, side, stamp, edge, *, owner):
    if (
        owner != "system"
        or type(side) is not int
        or side not in (-1, 1)
        or type(stamp) is not int
        or stamp % 900
        or stamp <= 3600
        or not np.isfinite(edge)
        or edge <= 0
        or prior.shape != (3, 6)
        or minutes.shape != (45, 6)
    ):
        raise ValueError("closed system input only")
    check_rows(prior, stamp - 3600, stamp - 900)
    check_rows(minutes, stamp - 2700, stamp)
    if min(prior[:, 5]) <= 0:
        raise ValueError("missing context")
    close = prior[:, 4] * side
    body = (prior[:, 4] - prior[:, 1]) * side
    impulse = any(
        c > side * edge
        and b > 0
        and 2 * D(str(c)) >= side * (D(str(r[2])) + D(str(r[3])))
        for c, b, r in zip(close, body, prior, strict=True)
    )
    adverse = all(body < 0) and all(np.diff(close) < 0)
    active = bool(np.all(minutes[:, 5] > 0))
    seq = []
    wave = False
    if active:
        m = aggregate(minutes.reshape(9, 5, 6))
        h = side * m[:, 2 if side > 0 else 3]
        l = side * m[:, 3 if side > 0 else 2]
        seq = pivots(h, l)
        if len(seq) == 3 and seq[0][0] == -1:
            a, b, c = [v[2] for v in seq]
            wave = a <= c <= side * edge and side * m[-1, 4] > max(
                b, side * edge, side * m[-1, 1]
            )
    return {
        "impulse": int(impulse),
        "pressure": int(adverse),
        "active": int(active),
        "structure": int(wave),
        "turns": " ".join(str(x[1]) for x in seq),
    }


def extract(db, src, tape, prefix, flags):
    with np.load(src / "sessions.npz") as z:
        candles = dict(z)
    require(db.plans.keys() == flags.keys())
    out = []
    for k, p in db.plans.items():
        spec = db.table[k]
        f = flags[k]
        t = p.end
        m = candles[p.symbol]
        b = m[slice(*m[:, 0].searchsorted([t - 3600, t]))]
        a, _ = tape.prices("range", p.symbol)
        raw = a[slice(*a[:, 0].searchsorted([t - 900, t]))]
        bars = np.vstack((prefix[k], raw))
        edge = float(spec["edge"])
        require(
            t - 3600 >= int(spec["session"])
            and len(b) == 4
            and int(f["stamp"]) == t
            and f["family"] == spec["family"]
            and int(f["side"]) == p.side
        )
        s = context(b[:-1], bars, p.side, t, edge, owner="system")
        v = aggregate(bars.reshape(3, 15, 6))
        require(
            np.allclose(v[:, :5], b[1:, :5], atol=1e-10, rtol=1e-9)
            and np.allclose(v[:, 5], b[1:, 5], atol=1e-6, rtol=1e-5)
        )
        old = flag(raw, edge, p.side, t, owner="system")
        require(
            all(int(f[y]) == old[y] for y in ("valid", "breakout", "second", "both"))
        )
        out.append(dict(**f, **s))
    return out


def routes(f, *, raw):
    prior = raw or bool(int(f["positive"]))
    if f["family"] not in ("continuation", "rejection"):
        raise ValueError("unknown family")
    trend = f["family"] == "continuation"
    br, second, both, impulse, pressure, shape = (
        bool(int(f[k]))
        for k in ("breakout", "second", "both", "impulse", "pressure", "structure")
    )
    require(both == (br and second))
    trend_ok = trend and impulse and br
    turn_ok = not trend and not pressure and second
    split = prior and (both or trend_ok or turn_ok)
    wave = shape and (br or second) and not pressure
    result = {
        BASE: prior and both,
        "prior_only": prior,
        "trend_only": prior and (both or trend_ok),
        "turn_only": prior and (both or turn_ok),
        "simple": prior and (br if trend else second),
        "strict": prior and both and (impulse if trend else not pressure),
        "split": split,
        "wave": split or prior and wave,
        "independent": split or wave,
        "split_mid": split,
        "split_mix": split,
    }
    result.update({k: result[v] for k, v in EXTRA.items()})
    return result


def admissions(rows, scope, pool, start):
    selected = {a: set() for a in NAMES}
    for f in rows:
        if (int(f["rank"]) > 12) != (pool == "reserve") or int(f["stamp"]) < start:
            continue
        for name, ok in routes(f, raw=scope != "both").items():
            if ok:
                selected[name].add(f["key"])
    return selected
