"""Audit raw pre-order features, monthly censoring, OOS comparisons and final decisions."""

import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from boost92_review import group
from compare import export, loadcsv
from pause95_review import major, matched
from quality97_model import FEATURES, check
from quality97_prepare import tapes
from trend70_data import date, day
from verify_minute import require
from wave71_audit import close


def rebuild(z, a):
    end = int(z["initial"])
    j = int(a[:, 0].searchsorted(end))
    x = a[max(0, j - 208) : j]
    if (
        len(x) != 208
        or not np.array_equal(x[:, 0], np.arange(end - 208 * 900, end, 900))
        or np.any(x[-4:, 5] <= 0)
    ):
        return None
    d = int(z["side"])
    out = []
    for i in range(0, len(x), 16):
        b = x[i : i + 16]
        b = b[b[:, 5] > 0]
        if not len(b):
            return None
        extreme = [d * b[:, 2], d * b[:, 3]]
        out.append((d * b[0, 1], np.max(extreme), np.min(extreme), d * b[-1, 4]))
    spread = [h - l for _, h, l, _ in out]
    op, h, l, c = out[-1]
    mid = median(spread[:-1])
    if h == l or mid <= 0:
        return None
    overlap = sum(
        max(0.0, min(u[1], v[1]) - max(u[2], v[2]))
        for u, v in zip(out[-7:-1], out[-6:], strict=True)
    )
    entry = float(z["entry"])
    return [
        abs(float(z["momentum"])),
        int(z["rank"]) / int(z["count"]),
        d * (entry - float(z["stop"])) / entry,
        (c - op) / (h - l),
        (h - c) / (h - l),
        (h - l) / mid,
        (c - out[-2][1]) / mid,
        (c - d * x[-4, 1]) / (h - l),
        (c - out[-7][3]) / sum(spread[-6:]),
        overlap / sum(spread[-6:]),
        sum(v[2] <= d * float(z["level"]) <= v[1] for v in out[:-1]),
        int(z["pushes"]),
    ]


def outcome(r):
    net = float(r["net"])
    risk = float(r["risk"])
    require(risk > 0 and int(r["t"]) < int(r["end"]) <= int(r["t"]) + 345600)
    close(float(r["back"]), float(r["peak"]) - net if float(r["peak"]) > 0 else 0.0)
    return [
        np.clip(net / risk, -1, 2),
        int(float(r["peak"]) > 1e-8 and net < -1e-8),
        min(float(r["back"]) / risk, 2),
    ]


def retrain(samples, m, cut):
    seq = [
        s
        for s in samples
        if s["pool"] != "side23"
        and s["m"] == m
        and s["filled"] == "1"
        and s["valid"] == "1"
        and int(s["t"]) < cut - 4 * 86400
        and int(s["end"]) < cut
    ]
    if len(seq) < 50:
        return None
    x = np.array([[float(p[k]) for k in FEATURES] for p in seq])
    y = np.array([outcome(p) for p in seq])
    mu, sd = np.mean(x, axis=0), np.std(x, axis=0)
    sd[sd < 1e-10] = 1.0
    z = np.clip((x - mu) / sd, -3, 3)
    # Independent augmented least-squares solver with an unpenalized intercept.
    n, k = z.shape
    design = np.vstack(
        [
            np.column_stack([np.ones(n), z]),
            np.column_stack([np.zeros(k), math.sqrt(50) * np.eye(k)]),
        ]
    )
    target = np.vstack([y, np.zeros((k, 3))])
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    return (
        len(seq),
        max(int(p["t"]) for p in seq),
        max(int(p["end"]) for p in seq),
        mu,
        sd,
        coeff,
        np.mean(y, axis=0),
    )


def verify_plan(z, pr, x, model):
    require(
        all(
            pr[k] == z[k]
            for k in ("pool", "window", "mode", "arm", "initial", "m", "s", "t")
        )
    )
    if x is None:
        require(all(not pr[k] for k in FEATURES))
    else:
        require(
            np.allclose(x, [float(pr[k]) for k in FEATURES], rtol=1e-10, atol=1e-12)
        )
    if x is None or model is None:
        require(
            all(
                float(pr[k]) == 0
                for k in (
                    "n",
                    "last_signal",
                    "last_end",
                    "value",
                    "safe",
                    "flip",
                    "naive",
                    "rate",
                )
            )
        )
        return
    n, t, e, mu, sd, coeff, avg = model
    require([n, t, e] == [int(pr[k]) for k in ("n", "last_signal", "last_end")])
    net, prob, back = np.r_[1.0, np.clip((np.asarray(x) - mu) / sd, -3, 3)] @ coeff
    require(
        np.allclose(
            [net, np.clip(prob, 0, 1), net - back / 2, avg[0], avg[1]],
            [float(pr[k]) for k in ("value", "flip", "safe", "naive", "rate")],
            rtol=0,
            atol=2e-10,
        )
    )


def errors(samples, lookup, dest):
    groups = defaultdict(list)
    for r in samples:
        key = r["pool"], r["s"], r["t"]
        p = lookup[key]
        if not int(p["n"]) or not int(r["filled"]):
            continue
        y, flip, _ = outcome(r)
        v = float(p["value"])
        groups[(r["pool"], r["m"])].append(
            (
                v,
                y,
                flip,
                (v - y) ** 2,
                (float(p["naive"]) - y) ** 2,
                (float(p["flip"]) - flip) ** 2,
                (float(p["rate"]) - flip) ** 2,
            )
        )
    metrics = []
    for (pool, m), rows in groups.items():
        a = np.array(rows)
        for label, b in (
            ("all", a),
            ("kept", a[a[:, 0] > 0]),
            ("rejected", a[a[:, 0] <= 0]),
        ):
            if not len(b):
                continue
            metrics.append(
                dict(
                    pool=pool,
                    m=m,
                    group=label,
                    n=len(b),
                    **dict(
                        zip(
                            (
                                "prediction",
                                "payoff",
                                "frequency",
                                "mse",
                                "constant_mse",
                                "brier",
                                "constant_brier",
                            ),
                            b.mean(axis=0),
                            strict=True,
                        )
                    ),
                )
            )
    export(dest / "errors.csv", metrics)


def admitted(v, pr):
    if not int(pr["n"]):
        return True
    if v == "value" or (v == "coin" and pr["m"] == "crypto"):
        return float(pr["value"]) > 0
    if v == "safe":
        return float(pr["safe"]) > 0
    if v == "flip":
        return float(pr["flip"]) < 0.5
    return True


def main(parent, folder, study, books, dest):
    check()
    dest.mkdir()
    data, _ = tapes(parent, folder)
    samples = loadcsv(study / "samples.csv")
    signals = group(study, "signals")
    fs = group(study, "forecasts")
    lookup = {}
    models = {}
    sigs = {}
    for key, seq in signals.items():
        pool, w, mode, arm = key
        raw = data[w if pool == "paired" else pool]
        for z, pr in zip(seq, fs[key], strict=True):
            t = int(z["initial"])
            cut = day(date(t)[:7] + "-01")
            mk = z["m"], cut
            if mk not in models:
                models[mk] = retrain(samples, *mk)
            sk = pool, w, z["s"], t, z["source"]
            if sk not in sigs:
                sigs[sk] = rebuild(z, raw[z["s"]][0])
            verify_plan(z, pr, sigs[sk], models[mk])
            if w in ("year", "full") and mode == "base" and arm == "bank":
                lookup[pool, z["s"], z["t"]] = pr
    for r in samples:
        z = lookup[r["pool"], r["s"], r["t"]]
        require(
            r["pool"]
            in {"annual", "side", "next", "fresh", "transfer", "joint", "side23"}
            and all(r[k] == z[k] for k in FEATURES)
        )
    errors(samples, lookup, dest)
    print("checked forecasts", sum(map(len, fs.values())), flush=True)
    del data, raw

    controls = group(books, "accounts")
    pairs = group(books, "pairs")
    trades = group(books, "trades")
    decisions = group(books, "decisions")
    results = []
    swaps = []
    for key, rows in controls.items():
        pool, w, m, arm = key
        v = arm.split("_")[-1]
        stock = arm.startswith("stock_")
        ref = (*key[:3], "stock_base" if stock else "base")
        src = (*key[:3], "stock" if stock else "bank")
        r = rows[0]
        b = controls[ref][0]
        p = pairs[key][0]
        expected = {}
        for sig, pred in zip(signals[src], fs[src], strict=True):
            if not admitted(v, pred):
                continue
            score = (
                2 + float(pred["value"])
                if v == "rank" and int(pred["n"])
                else float(sig["score"])
            )
            expected[sig["s"], sig["t"]] = score
        require(
            len(expected)
            == len(decisions[key])
            == int(r["offered"]) - int(r["withheld"])
        )
        for z in decisions[key]:
            close(float(z["score"]), expected.pop((z["s"], z["t"])))
        require(not expected and int(r["slots"]) <= 5)
        before = matched(trades[ref])
        after = matched(trades[key])
        for item in sorted(before.keys() ^ after.keys()):
            z = before.get(item) or after.get(item)
            swaps.append(
                {
                    "pool": pool,
                    "window": w,
                    "mode": m,
                    "arm": arm,
                    "s": z["s"],
                    "date": date(int(z["t"])),
                    "t": z["t"],
                    "side": z["side"],
                    "net": z["net"],
                    "effect": float(z["net"]) * (1 if item in after else -1),
                    "type": "add" if item in after else "lost",
                }
            )
        close(sum(float(z["net"]) for z in trades[key]), float(r["net"]))
        for k in ("net", "back", "dd", "worst"):
            close(float(r["change_" + k]), float(r[k]) - float(b[k]))
        good = (
            float(r["net"]) > 0
            and float(r["change_net"]) > 1e-8
            and float(r["change_back"]) <= 1e-8
            and float(r["change_dd"]) <= 1e-8
            and float(r["change_worst"]) >= -1e-8
            and int(p["worse"]) == 0
            and int(p["new_losses"]) == 0
            and int(r["positive_loss"]) <= int(b["positive_loss"])
        )
        maincase = major(pool, w, m) or (pool == "side23" and m in ("base", "stress"))
        results.append({**r, **p, "major": int(maincase), "pass": int(good)})
    require(len(results) == 924)
    export(dest / "review.csv", results)
    export(dest / "swaps.csv", swaps)
    print(
        "accounts, decisions, trades",
        len(controls),
        sum(map(len, decisions.values())),
        sum(map(len, trades.values())),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
