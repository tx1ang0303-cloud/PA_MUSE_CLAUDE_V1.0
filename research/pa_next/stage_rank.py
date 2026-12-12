"""PA features available at signal close, plus weekly weighted ridge and cluster uncertainty."""

import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from allocation import Scored, quality
from channel import DAY, WEEK, monday
from minute import unit
from waves import sessions


@lru_cache(maxsize=1)
def stock_ends():
    return {t + 1800: i // 2 for t, (_, i) in sessions().items() if i % 2 == 0}


FEATURES = (
    "side",
    "breakout",
    "interaction",
    "width",
    "first_r",
    "objective_r",
    "cost_fraction",
    "body",
    "close",
    "progress",
    "overlap",
    "excursion",
    "edge_room",
    "prior_leg",
    "last_leg",
    "volume",
    "turnover",
    "carry",
    "session",
)


def inputs(g, bars, rates, median_cap):
    p = g.plan
    d = p.side
    n = 13 if p.market == "stock" else 18
    width = 1800 if n == 13 else 14400
    ends = bars[:, 0]
    pos = int(ends.searchsorted(p.end))
    if (
        pos < n + 1
        or pos >= len(ends)
        or ends[pos] != p.end
        or ends[pos - 1] != p.extreme_end
        or ends[pos - n - 1] != p.wave_start
    ):
        raise ValueError("bar alignment")
    stamps = ends[pos - n - 1 : pos + 1]
    indices = (
        [stock_ends()[t] for t in stamps] if p.market == "stock" else stamps / width
    )
    if not (np.diff(indices) == 1).all():
        raise ValueError("missing bar")
    w = g.top - g.bottom
    prev = bars[pos - n - 1 : pos - 1]
    _, o, h, l, c, v = bars[pos]
    _, _, ph, pl, pc, _ = bars[pos - 1]
    if (
        w <= 0
        or max(prev[:, 2]) != g.top
        or min(prev[:, 3]) != g.bottom
        or p.decision_time != p.end
        or min(h - l, median_cap, v) <= 0
    ):
        raise ValueError("unconfirmed structure")
    leg = prev[-1, 4] - prev[0, 1]
    normal = np.median(prev[:, 5])
    if normal <= 0:
        return None
    rate_idx = int(rates[:, 0].searchsorted(p.end))
    if not rate_idx or rates[rate_idx - 1, 0] < p.end - 28800:
        return None
    burden = rates[(rates[:, 0] >= p.end - 3 * DAY) & (rates[:, 0] < p.end), 1].sum()
    R = unit(p)
    follow = 1 if g.family == "follow" else -1
    edge_side = d * follow
    points = (
        d,
        follow,
        d * follow,
        math.log(w / c),
        min(4, d * (g.partial - p.entry) / R),
        min(6, d * (p.target - p.entry) / R),
        0.0028 * p.entry / R,
        d * (c - o) / (h - l),
        d * (c - (h + l) / 2) / (h - l),
        d * (c - pc) / w,
        max(0, min(h, ph) - max(l, pl)) / max(h - l, ph - pl),
        edge_side * ((ph if edge_side == 1 else pl) - g.edge) / w,
        d * (c - g.edge) / w,
        d * leg / w,
        d * (prev[-1, 4] - prev[-4, 4]) / w,
        math.log(v / normal),
        math.log(median_cap),
        d * burden * c / R,
        (p.exit_by - p.end) / 23400 if p.exit_by else 0.0,
    )
    x = tuple(map(float, points))
    if not all(map(math.isfinite, x)):
        raise ValueError("nonfinite")
    return x


@dataclass(frozen=True)
class Record:
    key: str
    market: str
    signal: int
    settled: int
    reserved: bool
    features: tuple
    stress: float
    missing: int = 0


@dataclass(frozen=True)
class Model:
    asof: int
    market: str
    technique: str
    size: int
    weeks: int
    last_signal: int
    last_settlement: int
    center: np.ndarray
    scale: np.ndarray
    coeff: np.ndarray
    covariance: np.ndarray

    def predict(self, p, x):
        if (
            self.asof != monday(p.end)
            or self.market != p.market
            or self.last_signal >= self.asof - 4 * DAY
            or self.last_settlement >= self.asof
            or len(x) != len(FEATURES)
            or not np.isfinite(x).all()
            or not quality(p)
        ):
            raise ValueError("stale evidence or invalid feature")
        z = np.r_[1.0, np.clip((np.asarray(x) - self.center) / self.scale, -3, 3)]
        estimate = float(z @ self.coeff)
        se = math.sqrt(max(0.0, float(z @ self.covariance @ z)))
        if not math.isfinite(estimate + se):
            raise ValueError("invalid prediction")
        score = max(0, min(200, math.floor((estimate - se) * 100)))
        order = (
            Scored(**asdict(p), asof=self.asof, grade=score, model=self.technique)
            if score
            else None
        )
        if order is not None and quality(order) != score:
            raise AssertionError("bad grade")
        return estimate, se, order


def train(records, asof, market, technique):
    if (
        asof != monday(asof)
        or market not in ("stock", "crypto")
        or technique not in ("swing", "staged")
    ):
        raise ValueError("training identity")
    rows = [
        r
        for r in records
        if r.reserved is False
        and r.market == market
        and asof - 52 * WEEK <= r.signal < asof - 4 * DAY
        and r.signal < r.settled < asof
        and r.missing == 0
    ]
    if len(rows) != len({r.key for r in rows}):
        raise ValueError("duplicate evidence")
    weeks = [monday(r.signal) for r in rows]
    unique = sorted(set(weeks))
    n = len(unique)
    if len(rows) < 60 or n < 8:
        return None
    times = Counter(r.signal for r in rows)
    per = Counter(map(monday, times))
    weights = np.asarray(
        [1 / (n * per[w] * times[r.signal]) for r, w in zip(rows, weeks, strict=True)]
    )
    x = np.array([r.features for r in rows], dtype=float)
    y = np.array([r.stress for r in rows], dtype=float)
    if (
        x.shape != (len(rows), len(FEATURES))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("contaminated evidence")
    y = np.clip(y, -2.0, 2.0)
    center = weights @ x
    scale = np.sqrt(weights @ ((x - center) ** 2))
    scale[scale < 1e-8] = 1.0
    z = np.column_stack((np.ones(len(rows)), np.clip((x - center) / scale, -3.0, 3.0)))
    pen = 0.10 * np.eye(z.shape[1])
    pen[0, 0] = 0
    kernel = z.T * weights
    inv = np.linalg.inv(kernel @ z + pen)
    coef = inv @ (kernel @ y)
    # Cluster the scores by signal week, including same-clock orders together.
    scores = np.zeros((n, len(coef)))
    np.add.at(
        scores, np.searchsorted(unique, weeks), ((y - z @ coef) * weights)[:, None] * z
    )
    dev = scores @ inv.T
    dev -= dev.mean(axis=0)
    cov = dev.T @ dev * (n / (n - 1))
    return Model(
        asof,
        market,
        technique,
        len(rows),
        n,
        max(times),
        max(r.settled for r in rows),
        center,
        scale,
        coef,
        cov,
    )
