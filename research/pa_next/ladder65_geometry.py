"""PA65. Historical price room over the exact two-leg plan. No account calls."""

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal as D
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from attempt_run import inventory
from clock_panel import windows
from cohort_tail import extension
from compare import export, loadcsv
from exits import grid
from older_archive import sessions
from opening_paths import read
from opening_range import calendar
from quota_check import stress
from room_features import check_rows
from verify_minute import require

PRIOR = 20
FEE = D(".0019")
SLIP = D(".0005")
SOURCE = (
    ("history", "ny", "early"),
    ("aligned", "ny", "ny"),
    ("original", "fresh", "fresh"),
    ("original", "extra", "extra"),
)


def manifest():
    extension()
    raw = (
        Path(__file__)
        .with_name("ladder65_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "0242d47cdb31b2471fe10d314c5e7f613101f84c8400bcd354128341f998a4ac"
    )


def datasets(root, fit):
    rows = loadcsv(fit / "calls.csv")
    for group, panel, name in SOURCE:
        folder = root / "earlypath" if name == "early" else root / "later" / panel
        spec = (
            root / "early"
            if name == "early"
            else folder
            if panel == "fresh"
            else root / "later"
        )
        db = read(folder)
        meta = json.loads((spec / "specs.json").read_text(encoding="utf8"))
        keep = {
            x["key"]: x
            for x in rows
            if x["group"] == group and x["panel"] == panel and int(x["pattern"])
        }
        yield name, db, meta, keep


def clocks(early=False):
    out = {}
    for times in (
        [[*sessions()]]
        if early
        else [
            list(calendar()),
            list(windows(0)),
            list(windows(7)),
        ]
    ):
        for j, (a, b) in enumerate(times):
            require(a not in out)
            out[a] = (b, times[max(0, j - PRIOR) : j])
    return out


def freeze(root, fit, ny, extra, dest):
    """Optional packaging step from the original local PA49/57 public archives."""
    calendar = clocks()
    keep = defaultdict(set)
    for name, db, _, calls in datasets(root, fit):
        if name == "early":
            continue
        kind = "extra" if name == "extra" else "ny"
        for k in calls:
            t = int(db.table[k]["session"])
            keep[kind, db.plans[k].symbol].update(calendar[t][1])
    dest.mkdir()
    for kind, path in (("ny", ny), ("extra", extra)):
        samples = {}
        with np.load(path) as data:
            for source, sym in sorted(keep):
                if source != kind:
                    continue
                a = data[sym]
                mask = np.zeros(len(a), dtype=bool)
                for first, last in sorted(keep[kind, sym]):
                    mask[slice(*a[:, 0].searchsorted([first, last]))] = True
                samples[sym] = a[mask]
        np.savez_compressed(dest / (kind + ".npz"), **samples)


def history(t, stamp, clock, bars):
    if (
        t not in clock
        or type(stamp) is not int
        or (stamp - t) % 900
        or stamp < t + 4500
    ):
        raise ValueError("bad clock")
    cut, days = clock[t]
    if stamp > cut - 4500 or len(days) > PRIOR:
        raise ValueError("insufficient remaining time")
    offset = (stamp - t) // 900
    width = (cut - stamp) // 900 - 1
    last = 0
    for a, b in days:
        if a < last or b > t or (b - a) not in (12600, 23400):
            raise ValueError("invalid prior period")
        last = b
        day = bars[slice(*bars[:, 0].searchsorted([a, b]))]
        if len(day) * 900 != b - a:
            continue
        check_rows(day, a, b)
        part = day[offset : min(offset + width, len(day) - 1)]
        if len(part) >= 4 and min(day[:, 5]) > 0:
            yield a, b, part


@dataclass(frozen=True)
class Bracket:
    side: int
    trigger: D
    fill: D
    stop: D
    first: D
    last: D
    flat: D

    def cash(self, price, stopped=False):
        return (
            self.side * (price - self.fill)
            - FEE * (self.fill + price)
            - (SLIP * price if stopped else 0)
        )

    @property
    def risk(self):
        return -self.cash(self.stop, True)


def bracket(p, tick):
    d = p.side
    if (
        type(d) is not int
        or d not in (-1, 1)
        or not all(
            isfinite(v) and v > 0 for v in (p.entry, p.stop, p.partial, p.target, tick)
        )
    ):
        raise ValueError("bad bracket")
    trigger, stop, a, b = (D(str(v)) for v in (p.entry, p.stop, p.partial, p.target))
    e = D(str(grid(p.entry * (1 + d * 0.0005), tick, -d)))
    x = D(str(grid(e * (1 + d * FEE) / (1 - d * (FEE + SLIP)), tick, d)))
    if not (d * stop < d * trigger <= d * e < d * x < d * a < d * b):
        raise ValueError("unordered levels")
    return Bracket(d, trigger, e, stop, a, b, x)


def proxy(q, part):
    """Rebase the historical open to trigger. Move residual stop next bar only."""
    if len(part) < 4 or not np.isfinite(part).all() or min(part[:, 5]) <= 0:
        raise ValueError("bad history")
    pivot = D(str(part[0, 1]))
    d = q.side
    first = second = 0
    why = "end"
    half = q.cash(q.first)
    for row in part:
        op, hi, lo = (D(str(v)) * q.trigger for v in row[1:4])
        fav, adverse = (hi, lo) if d == 1 else (lo, hi)
        barrier = q.flat if first else q.stop
        if d * (adverse - barrier * pivot) <= 0:
            gap = d * (op - barrier * pivot) < 0
            price = op / pivot if gap else barrier
            tail = q.cash(price, True)
            why = "gap" if gap else "stop"
            break
        if d * (fav - q.first * pivot) >= 0:
            first = 1
        if d * (fav - q.last * pivot) >= 0:
            second = 1
            tail = q.cash(q.last)
            why = "target"
            break
    else:
        tail = q.cash(D(str(part[-1, 4])) * q.trigger / pivot)
    value = (half + tail) / 2 if first else tail
    return {
        "first": first,
        "second": second,
        "why": why,
        "net": float(value / q.risk),
        "continuation": float((tail - half) / q.risk) if first else None,
    }


def summarize(q, risk, samples):
    n = len(samples)
    if n > 20 or not isfinite(risk) or risk <= 0:
        raise ValueError("sample or risk")
    a, b = q.cash(q.first) / q.risk, q.cash(q.last) / q.risk
    full = (a + b) / 2
    eligible = n >= 15
    net = [r["net"] for r in samples]
    tail = [r["continuation"] for r in samples if r["first"]]
    if not all(isfinite(v) for v in net + tail):
        raise ValueError("invalid projection")
    mean = fsum(net) / n if n else 0.0
    trimmed = (fsum(net) - max(net)) / (n - 1) if n > 1 else 0.0
    gap = fsum(tail) / len(tail) if tail else 0.0
    loss = sum(not r["first"] and r["why"] in ("stop", "gap") for r in samples)
    gate = eligible and full >= 1
    path = gate and mean > 1e-10
    weak = eligible and len(tail) >= 5 and gap <= 0
    return {
        "n": n,
        "first": len(tail),
        "second": sum(r["second"] for r in samples),
        "stops": loss,
        "risk": float(q.risk),
        "pressure": risk,
        "first_r": float(a),
        "last_r": float(b),
        "full": float(full),
        "breakeven": float(1 / (1 + full)),
        "mean": mean,
        "trimmed": trimmed,
        "edge": gap if tail else None,
        "room": int(gate),
        "path": int(path),
        "durable": int(path and trimmed > 1e-10),
        "weak": int(weak),
        "unsure": int(weak or eligible and len(tail) < 5),
    }


def run(root, fit, dest, expected=None):
    manifest()
    plans = []
    slices = []
    for name, db, meta, calls in datasets(root, fit):
        clock = clocks(name == "early")
        path = (
            root / "early" / "sessions.npz"
            if name == "early"
            else root / "clocks" / ("extra.npz" if name == "extra" else "ny.npz")
        )
        with np.load(path) as data:
            bars = {
                sym: data[sym] for sym in sorted({db.plans[k].symbol for k in calls})
            }
        for k, r in calls.items():
            p = db.plans[k]
            spec = meta[p.symbol]
            t = int(db.table[k]["session"])
            q = bracket(p, float(spec["tickSz"]))
            cost = stress(p, spec, 1) / float(spec["ctVal"])
            rows = [
                dict(
                    key=k,
                    start=a,
                    end=b,
                    offset=int(part[0, 0]),
                    length=len(part),
                    **proxy(q, part),
                )
                for a, b, part in history(t, p.end, clock, bars[p.symbol])
            ]
            require(len(rows) == int(r["n"]) and p.end == int(r["stamp"]))
            plans.append(
                dict(
                    key=k,
                    source=name,
                    stamp=p.end,
                    session=t,
                    symbol=p.symbol,
                    market=p.market,
                    family=r["family"],
                    side=p.side,
                    rank=r["rank"],
                    tick=spec["tickSz"],
                    entry=float(q.fill),
                    stop=float(q.stop),
                    flat=float(q.flat),
                    one=float(q.first),
                    two=float(q.last),
                    **summarize(q, cost, rows),
                )
            )
            slices.extend(rows)
        print(name, len(calls), flush=True)
    require(len(plans) == len({r["key"] for r in plans}) == 1422)
    dest.mkdir()
    export(dest / "plans.csv", plans)
    export(dest / "paths.csv", slices)
    if expected:
        require(inventory(expected) == inventory(dest))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*map(Path, sys.argv[2:]))
    else:
        run(*map(Path, sys.argv[1:]))
