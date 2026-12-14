"""Forward-only PA payoff estimates; all decisions happen before entry."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from ride96_trade import check as earlier
from trend70_data import date, day
from verify_minute import require

ARMS = ("base", "value", "rank", "safe", "flip", "coin")
TRAIN = ("transfer", "annual", "side", "next", "fresh", "joint")
FEATURES = [
    "efficiency",
    "rank_fraction",
    "distance",
    "body",
    "wick",
    "expansion",
    "break_close",
    "last_hour",
    "drift",
    "overlap",
    "retests",
    "pushes",
]


def check():
    earlier()
    data = Path(__file__).with_name("quality97_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(data.encode()).hexdigest()
        == "95f6b4134e661011c572798ff15a6cb77124b8e7eda29b84d6d6dedf1d638f00"
    )


def month(t):
    return day(date(t)[:7] + "-01")


def features(p, a):
    end = p.initial
    j = int(a[:, 0].searchsorted(end))
    b = a[max(0, j - 13 * 16) : j]
    if (
        len(b) != 208
        or b[0, 0] != end - 208 * 900
        or b[-1, 0] != end - 900
        or not np.all(np.diff(b[:, 0]) == 900)
    ):
        return None
    blocks = b.reshape(13, 16, 6)
    if not np.all(blocks[:, :, 5].sum(axis=1) > 0) or min(b[-4:, 5]) <= 0:
        return None
    d = p.side
    real = blocks[:, :, 5] > 0
    hi = np.max(np.where(real, d * blocks[:, :, 2 if d > 0 else 3], -np.inf), axis=1)
    lo = np.min(np.where(real, d * blocks[:, :, 3 if d > 0 else 2], np.inf), axis=1)
    width = hi - lo
    opening = d * blocks[-1, np.argmax(real[-1]), 1]
    close = d * np.array([v[m][-1, 4] for v, m in zip(blocks, real, strict=True)])
    c = close[-1]
    w = width[-1]
    med = np.median(width[:-1])
    if w <= 0 or med <= 0 or p.count <= 0:
        return None
    overlap = np.maximum(
        0, np.minimum(hi[-6:], hi[-7:-1]) - np.maximum(lo[-6:], lo[-7:-1])
    )
    level = d * p.level
    tests = np.count_nonzero((lo[:-1] <= level) & (hi[:-1] >= level))
    x = np.array(
        [
            abs(p.momentum),
            p.rank / p.count,
            p.R / p.entry,
            (c - opening) / w,
            (hi[-1] - c) / w,
            w / med,
            (c - hi[-2]) / med,
            (c - d * b[-4, 1]) / w,
            (c - close[-7]) / sum(width[-6:]),
            sum(overlap) / sum(width[-6:]),
            tests,
            p.pushes,
        ],
        float,
    )
    require(len(x) == len(FEATURES) and np.isfinite(x).all())
    return x


def fit(samples, market, at):
    past = [
        r
        for r in samples
        if r["pool"] in TRAIN
        and r["m"] == market
        and r["end"] < at
        and r["t"] + 96 * 3600 < at
        and r["filled"]
        and r["valid"]
    ]
    if len(past) < 50:
        return None
    x = np.array([r["x"] for r in past])
    y = np.array([r["y"] for r in past])
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-10] = 1
    v = np.clip((x - mu) / sd, -3, 3)
    mean = v.mean(axis=0)
    v -= mean
    avg = y.mean(axis=0)
    beta = np.linalg.solve(v.T @ v + 50 * np.eye(x.shape[1]), v.T @ (y - avg))
    return (
        len(x),
        max(r["t"] for r in past),
        max(r["end"] for r in past),
        mu,
        sd,
        mean,
        avg,
        beta,
    )


def predict(x, model):
    if x is None or model is None:
        return {
            "n": 0,
            "last_signal": 0,
            "last_end": 0,
            "value": 0.0,
            "flip": 0.0,
            "safe": 0.0,
            "naive": 0.0,
            "rate": 0.0,
        }
    n, latest, closed, mu, sd, mean, avg, beta = model
    value, prob, cost = avg + (np.clip((x - mu) / sd, -3, 3) - mean) @ beta
    return {
        "n": n,
        "last_signal": latest,
        "last_end": closed,
        "value": round(float(value), 10),
        "flip": round(float(np.clip(prob, 0, 1)), 10),
        "safe": round(float(value - 0.5 * cost), 10),
        "naive": round(float(avg[0]), 10),
        "rate": round(float(avg[1]), 10),
    }


def apply(p, row, arm):
    require(arm in ARMS)
    if arm == "base" or not int(row["n"]):
        return p
    require(
        int(row["last_signal"]) + 345600 < month(p.initial)
        and int(row["last_end"]) < month(p.initial)
    )
    if arm == "rank":
        return replace(p, score=round(2.0 + float(row["value"]), 10))
    if arm == "coin" and p.m != "crypto":
        return p
    if arm == "flip":
        return p if float(row["flip"]) < 0.5 else None
    return p if float(row["safe" if arm == "safe" else "value"]) > 0 else None
