"""Cross-sectional breakout participation using completed candles only."""

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from channel82_signal import tag
from early83_signal import convert
from failure85_signal import Signal
from failure85_signal import check as previous
from failure85_signal import simulate as replay
from prepare import aggregate
from trend70_data import date
from value75_signals import build
from verify_minute import require
from wave71_rank import DAY, FOUR, midnight

ARMS = (
    "guard",
    "clock",
    "veto",
    "lag",
    "outside",
    "follow",
    "failed",
    "lead",
    "uncrowded",
    "rival",
    "combined",
)
INVERSE = {"SOXS", "SQQQ"}
OTHER = {"UVXY", "TMF", "USO"}
EXCLUDED = INVERSE | OTHER | {"TQQQ", "SOXL"}


def check():
    previous()
    p = Path(__file__).with_name("peers86_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "26f0792538f6cff851c38928312b90ac7fb8c65109e29144be60c0ff35ec3eee"
    )


def category(n, held, advanced):
    require(0 <= advanced <= held <= n)
    if n < 3:
        return "sparse"
    if 2 * held < n:
        return "failed"
    if 2 * advanced > n:
        return "follow"
    return "mixed"


@dataclass(frozen=True)
class Peer:
    s: str
    t: int
    side: int
    age: int
    level: float
    close: float
    now: float


def scan(s, a, ends):
    """Evaluate requested decision times in batches, taking the last breakout before each."""
    if not ends:
        return
    end = np.array(sorted(ends), dtype=np.int64)
    require(all(end % FOUR == 0))
    k = a[:, 0].searchsorted(end)
    active = k >= 400
    if not active.any():
        return
    k, end = k[active], end[active]
    idx = k[:, None] + np.arange(-400, 0)
    cut = a[idx]
    good = (
        (cut[:, :, 0] == end[:, None] + np.arange(-400, 0) * 900).all(axis=1)
        & (cut[:, -1, 5] > 0)
        & np.isfinite(cut).all(axis=(1, 2))
    )
    if not good.any():
        return
    x = aggregate(cut[good].reshape(-1, 16, 6)).reshape(-1, 25, 6)
    ok = (x[:, :, 5] > 0).all(axis=1)
    x, end = x[ok], end[good][ok]
    for d, column in ((1, 2), (-1, 3)):
        high = d * x[:, :, column]
        level = np.lib.stride_tricks.sliding_window_view(high, 18, axis=1)[:, :6].max(
            axis=-1
        )
        close = x[:, 18:24, 4]
        crossed = d * close > level
        for i in np.flatnonzero(crossed.any(axis=1)):
            j = 5 - int(crossed[i, ::-1].argmax())
            yield Peer(
                s,
                int(end[i]),
                d,
                6 - j,
                float(d * level[i, j]),
                float(close[i, j]),
                float(x[i, -1, 4]),
            )


def votes(p, panel):
    side = p.side * (-1 if p.s in INVERSE else 1)
    row = {"vote_side": side, "exempt": int(p.s in OTHER)}
    for prefix, at, d in (
        ("own", p.t, side),
        ("opposite", p.t, -side),
        ("stale", p.t - DAY, side),
    ):
        peers = (
            []
            if p.s in OTHER
            else [z for z in panel.get((p.m, at, d), ()) if z.s != p.s]
        )
        n = len(peers)
        held = sum(d * (z.now - z.level) > 0 for z in peers)
        advanced = sum(d * (z.now - z.close) > 0 for z in peers)
        row.update(
            {
                prefix + "_n": n,
                prefix + "_held": held,
                prefix + "_advanced": advanced,
                prefix: category(n, held, advanced),
            }
        )
    return row


def admit(r, arm):
    x = r["own"]
    keep = x != "failed"
    clear = r["opposite"] != "follow"
    return {
        "guard": True,
        "clock": True,
        "veto": keep,
        "lag": r["stale"] != "failed",
        "outside": x == "sparse" or 2 * r["own_held"] > r["own_n"],
        "follow": x == "follow",
        "failed": x == "failed",
        "lead": x == "sparse",
        "uncrowded": x != "follow",
        "rival": clear,
        "combined": keep and clear,
    }[arm]


@dataclass
class Universe:
    parents: list
    labels: dict
    peers: list

    def between(self, lo, hi):
        plans = [p for p in self.parents if lo <= p.t < hi]
        return Universe(plans, self.labels, self.peers)

    def choose(self, arm):
        return [p for p in self.parents if admit(self.labels[p.s, p.t], arm)]


def generate(data, specs, ranks, lo, hi):
    base = [
        p for p in build(data, specs, ranks, lo, hi) if p.pushes >= 2 and lo <= p.t < hi
    ]
    flags = tag(base, data)
    plans = [
        Signal(
            **asdict(convert(p, not flags[p.s, p.t].admit("protect"))),
            origin=p.t,
            source="parent",
        )
        for p in base
    ]
    ends = defaultdict(set)
    for p in plans:
        require(specs[p.s]["market"] == p.m and p.t % FOUR == 0)
        ends[p.m].update((p.t, p.t - DAY))
    index = defaultdict(list)
    peers = []
    for s in sorted(data):
        if s in EXCLUDED:
            continue
        m = specs[s]["market"]
        for z in scan(s, data[s][0], ends[m]):
            index[m, z.t, z.side].append(z)
            peers.append(z)
    labels = {(p.s, p.t): votes(p, index) for p in plans}
    require(len(labels) == len(plans))
    return Universe(plans, labels, peers)


def simulate(ps, data, specs, rates, arm, lo, hi, kw):
    require(arm in ARMS)
    return replay(
        ps, {}, data, specs, rates, "guard" if arm == "guard" else "clock", lo, hi, kw
    )


def concentration(trades):
    by = defaultdict(float)
    for r in trades:
        by[midnight(r["start"])] += r["net"]
    top = min(by, key=lambda t: (-by[t], t)) if by else None
    best = by.get(top, 0.0)
    net = sum(by.values())
    long = [r["net"] for r in trades if r["side"] > 0]
    return {
        "entry_days": len(by),
        "best_date": date(top) if top is not None else "",
        "best_value": best,
        "exday": net - best,
        "long_count": len(long),
        "long_net": sum(long),
        "short_net": net - sum(long),
    }
