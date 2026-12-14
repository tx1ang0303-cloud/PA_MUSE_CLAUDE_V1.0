"""Label completed isolated reference entries, then lock monthly out-of-time scores."""

import sys
from dataclasses import asdict
from pathlib import Path

from boost92_data import load as annual
from boost92_review import group
from cluster89_post import Context
from compare import export, loadcsv
from edge93_data import load as newer
from edge93_signal import choose, delayed, draft
from floor72_run import MAIN
from lock94_data import load as fresh
from lock94_trade import Lock
from pause95_data import load as side
from pause95_stock import unpack
from quality97_data import load as blind
from quality97_model import FEATURES, TRAIN, check, features, fit, month, predict
from swing87_engine import policy
from tranche90_run import select
from trend70_account import size
from trend70_data import day
from trend91_data import load as transfer
from triangle88_run import pairs
from triangle88_signal import generate
from value75_panel import panel, rank


def tapes(parent, folder):
    joint, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    data = {
        "joint": joint,
        "original": joint,
        "outside": joint,
        "annual": annual(folder / "year22"),
        "side": side(folder / "side22"),
        "next": newer(folder / "year23"),
        "fresh": fresh(folder / "year24"),
        "transfer": transfer(folder / "external"),
        "side23": blind(folder / "side23"),
    }
    data.update({w: d for w, _, d, *_ in pairs(parent)})
    return data, specs


def extend(raw, specs):
    specs = {s: specs[s] for s in raw}
    lo, mid, hi = map(day, ("2023-01-01", "2023-07-01", "2024-01-01"))
    ideas = generate(raw, specs, rank(raw, specs), lo, hi)
    ctx = Context()
    for w, x, y in (("year", lo, hi), ("first", lo, mid), ("second", mid, hi)):
        old = select(ctx, w, [p for p in ideas if x <= p.t < y], x, y)["tandem"]
        seq = choose([draft(p, raw[p.s][0]) for p in old], raw, specs, y, "bank")
        for m in MAIN:
            plans = (
                [v for p in seq if (v := delayed(p, raw[p.s][0], y))]
                if m == "delay"
                else seq
            )
            yield (
                {
                    "pool": "side23",
                    "window": w,
                    "mode": m,
                    "arm": "bank",
                    "lo": x,
                    "hi": y,
                    "n": len(plans),
                },
                plans,
            )


def probe(p, a, rates, specs, hi):
    sizing = size(p, specs[p.s], 500.0, 0.0, 0.0)
    if not sizing:
        return None
    z = Lock(
        p,
        policy("clock", [p], MAIN["stress"]),
        float(specs[p.s]["tickSz"]),
        sizing,
        specs=specs,
        style="bank",
    )
    idx = int(a[:, 0].searchsorted(p.t))
    for t in range(p.t, min(hi, p.t + 96 * 3600), 900):
        if not z.start and t >= p.initial + 28800:
            return None
        if idx >= len(a) or a[idx, 0] != t:
            return None
        z.step(t, a[idx], rates.get(t, 0.0))
        idx += 1
        if z.tag:
            return z.ledger() if z.start else None
    return None


def main(parent, folder, dest):
    check()
    dest.mkdir()
    data, specs = tapes(parent, folder)
    windows = loadcsv(folder / "seed/windows.csv")
    signals = loadcsv(folder / "seed/signals.csv")
    for row, plans in extend(data["side23"], specs):
        windows.append(row)
        signals.extend(
            {k: row[k] for k in ("pool", "window", "mode", "arm")} | asdict(p)
            for p in plans
        )
    export(dest / "windows.csv", windows)
    export(dest / "signals.csv", signals)
    groups = group(dest, "signals")
    samples = []
    for pool in (*TRAIN, "side23"):
        window = "full" if pool == "joint" else "year"
        hi = next(
            int(z["hi"]) for z in windows if z["pool"] == pool and z["window"] == window
        )
        raw = data[pool]
        rates = {s: dict(f) for s, (_, f) in raw.items()}
        for z in groups[pool, window, "base", "bank"]:
            p = unpack(z)
            a = raw[p.s][0]
            x = features(p, a)
            r = probe(p, a, rates[p.s], specs, hi)
            sample = {
                "pool": pool,
                "s": p.s,
                "m": p.m,
                "t": p.t,
                "valid": int(x is not None),
                "filled": int(bool(r)),
                "end": r["end"] if r else 0,
                "risk": r["risk"] if r else 0,
                "net": r["net"] if r else 0,
                "peak": r["peak"] if r else 0,
                "back": r["back"] if r else 0,
                "x": x,
                "y": (
                    max(-1, min(2, r["net"] / r["risk"])),
                    int(r["net"] < -1e-8 and r["peak"] > 1e-8),
                    min(2, r["back"] / r["risk"]),
                )
                if r
                else None,
            }
            samples.append(sample)

    def xs(x):
        return dict(
            zip(FEATURES, x if x is not None else [""] * len(FEATURES), strict=True)
        )

    export(
        dest / "samples.csv",
        [
            {k: v for k, v in r.items() if k not in ("x", "y")} | xs(r["x"])
            for r in samples
        ],
    )
    models = {}
    forecasts = []
    for k, seq in groups.items():
        pool, w, _m, _arm = k
        raw = data[w if pool == "paired" else pool]
        for z in seq:
            p = unpack(z)
            key = p.m, month(p.initial)
            if key not in models:
                models[key] = fit(samples, *key)
            x = features(p, raw[p.s][0])
            forecast = predict(x, models[key])
            forecasts.append(
                {
                    i: z[i]
                    for i in ("pool", "window", "mode", "arm", "s", "t", "initial", "m")
                }
                | xs(x)
                | forecast
            )
    export(dest / "forecasts.csv", forecasts)
    print(
        len(signals),
        len(windows),
        len(samples),
        sum(s["filled"] for s in samples),
        len(forecasts),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
