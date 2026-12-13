"""Descriptive paired diagnostics. Outcomes are never supplied to an admission rule."""

from collections import defaultdict
from datetime import datetime

import numpy as np

from archive import TZ
from compare import export, loadcsv
from protect_review import select
from recent_inputs import SHIFT
from room_features import RULES
from verify_minute import require, same


def loss(a):
    return float(np.mean(a)) if len(a) else None


def placebo(group, accepted, rng, repeat=1999):
    """Same number of trades per market, setup family and calendar quarter."""
    buckets = defaultdict(list)
    for i, r in enumerate(group):
        dt = datetime.fromtimestamp(int(r["stamp"]), TZ)
        buckets[r["market"], r["family"], dt.year, (dt.month - 1) // 3].append(i)
    n = int(sum(accepted))
    if not n:
        return {
            "matched": None,
            "p_upper": None,
            "low": None,
            "high": None,
            "exchangeable": 0,
        }
    sims = np.zeros(repeat)
    variable = 0
    for ids in buckets.values():
        m = int(sum(accepted[i] for i in ids))
        if m == 0:
            continue
        vals = np.asarray([float(group[i]["net_r"]) for i in ids])
        if m == len(ids):
            sims += vals.sum()
            continue
        variable += m
        orders = np.argpartition(rng.random((repeat, len(ids))), m - 1, axis=1)[:, :m]
        sims += vals[orders].sum(1)
    sims /= n
    score = (
        sum(float(r["net_r"]) for r, yes in zip(group, accepted, strict=True) if yes)
        / n
    )
    return {
        "matched": float(sims.mean()),
        "p_upper": (1 + int(sum(sims >= score - 1e-10))) / (repeat + 1),
        "low": float(np.percentile(sims, 2.5)),
        "high": float(np.percentile(sims, 97.5)),
        "exchangeable": variable,
    }


def report(root, dest, xs, ys, meta, origins):
    control = {int(r["cutoff"]): r for r in meta}
    by_signal = []
    by_fill = []
    diagnostics = []
    allrows = []
    rng = np.random.default_rng(48019)
    for pool in ("primary", "reserve", "recent"):
        st = SHIFT if pool == "recent" else origins[0]
        eligible = [
            k
            for k, r in xs.items()
            if int(r["stamp"]) >= st and (int(r["rank"]) > 12) == (pool == "reserve")
        ]
        sample = [{**xs[k], **ys[k]} for k in eligible if k in ys]
        rated = [x for x in sample if x["net_hat"]]
        for market in ("all", "stock", "crypto"):
            part = [x for x in rated if market == "all" or x["market"] == market]
            pred = np.array([float(x["risk_hat"]) for x in part])
            dead = np.array([float(x["dead"]) for x in part])
            base = np.array(
                [float(control[int(x["cutoff"])]["base_dead"]) for x in part]
            )
            net = np.array([float(x["net_hat"]) for x in part])
            raw = np.array([float(x["net_r"]) for x in part])
            reference = np.array(
                [float(control[int(x["cutoff"])]["base_net"]) for x in part]
            )
            diagnostics.append(
                {
                    "sample": pool,
                    "market": market,
                    "n": len(part),
                    "fail": loss(dead),
                    "prediction": loss(pred),
                    "brier": loss((pred - dead) ** 2),
                    "naive_brier": loss((base - dead) ** 2),
                    "mae": loss(abs(net - raw)),
                    "naive_mae": loss(abs(reference - raw)),
                    "avg_hat": loss(net),
                    "avg_r": loss(raw),
                }
            )
        trades = loadcsv(root / (pool + "_14") / "trades.csv")
        base = {r["key"]: r for r in select(trades, variant="union")}
        accounts = loadcsv(root / (pool + "_14") / "accounts.csv")
        for rule in ("union", *RULES):
            use = {k for k in eligible if rule == "union" or int(xs[k][rule])}
            yes = [r["key"] in use for r in sample]
            take = [r for r in sample if r["key"] in use]
            picked = [float(r["net_r"]) for r in take]
            name = rule if rule == "union" else rule + "_free"
            acc = select(accounts, variant=name)[0]
            same(len(use), acc["signals"])
            same(len(take), acc["triggers"])
            by_signal.append(
                dict(
                    sample=pool,
                    rule=rule,
                    plans=len(use),
                    n=len(take),
                    dead=sum(int(x["dead"]) for x in take),
                    first=sum(int(x["first"]) for x in take),
                    avg=loss(picked),
                    winners=sum(x > 0 for x in picked),
                    **placebo(sample, yes, rng),
                )
            )
            current = {r["key"]: r for r in select(trades, variant=name)}
            if rule == "positive":
                for k in eligible:
                    f = current.get(k)
                    if k not in use and k not in base:
                        continue
                    allrows.append(
                        {
                            "sample": pool,
                            "key": k,
                            "stamp": xs[k]["stamp"],
                            "symbol": xs[k]["symbol"],
                            "market": xs[k]["market"],
                            "original": base.get(k, {}).get("net"),
                            "admitted": int(k in use),
                            "predicted": xs[k]["net_hat"],
                            "pred_dead": xs[k]["risk_hat"],
                            "reached": int(k in ys),
                            "first": ys.get(k, {}).get("first"),
                            "never_cover": ys.get(k, {}).get("dead"),
                            "trade": f["net"] if f else None,
                        }
                    )
            keep = base.keys() & use
            out = base.keys() - use

            def aggregate(keys, base=base):
                return sum(float(base[k]["net"]) for k in sorted(keys))

            same(aggregate(keep), acc["fixed"])
            same(len(current.keys() - base.keys()), acc["new"])
            require(current.keys() <= use)
            by_fill.append(
                {
                    "sample": pool,
                    "rule": rule,
                    "original": len(base),
                    "retained": len(keep),
                    "kept_dead": sum(int(ys[k]["dead"]) for k in keep),
                    "skipped_dead": sum(int(ys[k]["dead"]) for k in out),
                    "skipped_wins": sum(float(base[k]["net"]) > 0 for k in out),
                    "skipped_win_value": aggregate(
                        [k for k in out if float(base[k]["net"]) > 0]
                    ),
                    "skipped_loss_value": aggregate(
                        [k for k in out if float(base[k]["net"]) < 0]
                    ),
                    "fixed": aggregate(keep),
                    "account": acc["net"],
                    "new": acc["new"],
                    "new_value": sum(
                        float(current[k]["net"])
                        for k in sorted(current.keys() - base.keys())
                    ),
                }
            )
    for name, values in [
        ("placebo", by_signal),
        ("attribution", by_fill),
        ("forecast", diagnostics),
        ("screen", allrows),
    ]:
        export(dest / (name + ".csv"), values)
