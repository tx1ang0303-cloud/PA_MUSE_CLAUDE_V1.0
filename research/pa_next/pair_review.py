"""Verify all accounts vs PA50, settled paths, counterfactuals and predeclared gates."""

import sys
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from compare import export, loadcsv
from context_checks import realized
from opening_study import POOLS
from pair_audit import check_panel
from pair_paths import ARMS, FEES, PAIRS, manifest
from pair_side import VETO
from slice_study import inputs
from verify_minute import require, same

MODES = ("capped", "solo")
LABELS = (*ARMS, *VETO)


def pick(rows, **filters):
    return [r for r in rows if all(str(x) == r[k] for k, x in filters.items())]


def idx(rows, field):
    result = {r[field]: r for r in rows}
    require(len(result) == len(rows))
    return result


def seen(a):
    return float(a["peak"]) > 1e-8


def attribution(trades):
    losers = [x for x in trades if not seen(x)]
    light = fsum(float(x["net"]) for x in losers)
    peaks = fsum(float(x["peak"]) for x in trades if seen(x))
    n = len(trades)
    trapped = fsum(min(float(x["net"]), 0) for x in trades if seen(x))
    winner = fsum(max(float(x["net"]), 0) for x in trades if seen(x))
    same(light + trapped + winner, fsum(float(x["net"]) for x in trades))
    return {
        "n": n,
        "never": len(losers),
        "never_pnl": light,
        "loss_after_peak": trapped,
        "kept": winner,
        "peak_sum": peaks,
        "perfect_peak_only": light + peaks,
        "share_needed": (-light / peaks if peaks else None),
    }


def checks(total, starts, past, base, series, full, label):
    okay = {
        "positive": all(float(x["net"]) > 0 for x in starts),
        "fees": all(float(x["net"]) > 0 for x in full),
        "stress": all(float(x["stress"]) > 0 for x in starts),
        "first": all(not int(x["first_loss"]) for x in starts),
        "limits": all(
            int(x["slots"]) <= 5
            and float(x["max_single"]) <= 0.00250001
            and float(x["max_total"]) <= 0.01250001
            and not int(x["breaches"])
            for x in starts
        ),
        "no_growth": all(
            not int(x[label + "_" + m])
            for x in starts
            for m in ("added_orders", "raised_orders", "added", "larger", "worse")
        ),
        "no_drawdown_increase": all(
            float(x["dd_cash"]) <= float(past[x["fee"], x["start"]]["dd_cash"]) + 1e-8
            for x in starts
        ),
        "no_giveback": all(
            float(x["giveback"]) <= 1e-8
            and float(x["back"]) <= 1e-8
            and not int(x["positive_to_loss"])
            and float(x["nav_back"]) <= 1e-8
            for x in starts
        ),
        "markets": min(float(total[k + "_less_best"]) for k in ("crypto", "stock")) > 0,
        "interval": float(total["lower"]) > 0 and float(total[label + "_lower"]) > 0,
        "periods": all(float(x["net"]) > 0 for x in series),
        "improves": float(total["net"]) > float(base["net"]),
        "loss": all(
            float(total[k]) >= float(base[k]) - 1e-8 for k in ("debit", "worst")
        ),
        "streak": int(total["streak"]) <= int(base["streak"]),
        "relative_dd": float(total["dd"]) <= float(base["dd"]) + 1e-10,
        "fixed_losses": all(not int(x["fixed_worse"]) for x in full),
    }
    require(len(full) == 3 and starts)
    return {
        "passed": int(all(okay.values())),
        "failed": " ".join(k for k, v in okay.items() if not v),
    }


def review(panel, src, prior, paths, books, pa50, dest, origins):
    dest.mkdir()
    bank = check_panel(src, prior, paths, dest)
    masks = {v: idx(pick(loadcsv(books / "side.csv"), variant=v), "key") for v in VETO}
    evidence = idx(loadcsv(prior / "evidence.csv"), "key")
    for lookup in masks.values():
        require(lookup.keys() == evidence.keys())
        for k, r in lookup.items():
            require(int(r["admit"]) == int(evidence[k]["positive"]) * int(r["raw"]))
    gates, diagnostics, controls = [], [], []
    for sample in POOLS:
        data = books / sample
        full = loadcsv(data / "accounts.csv")
        starts = loadcsv(data / "starts.csv")
        matches = loadcsv(data / "paired.csv")
        trades = loadcsv(data / "trades.csv")
        series = (
            loadcsv(data / "periods.csv") + loadcsv(data / "continuous.csv")
            if sample != "recent"
            else []
        )
        size = len(origins) if sample != "recent" else 1
        require(
            len(full) == len(MODES) * len(LABELS) * len(FEES)
            and len(starts) == size * len(full)
        )
        for mode in MODES:
            for bp in FEES:
                prev = (
                    pa50 / "solo" / panel / sample
                    if mode == "solo"
                    else pa50 / "first" / panel / "positive_free" / f"{sample}_{bp}"
                )
                orig = loadcsv(prev / "starts.csv")
                prior_tx = loadcsv(prev / "trades.csv")
                common = {"mode": mode, "fee": bp}
                ctrl = idx(pick(trades, **common, variant="sync"), "key")
                for v in LABELS:
                    tag = dict(**common, variant=v)
                    (total,) = pick(full, **tag)
                    first, *others = pick(starts, **tag)
                    tx = pick(trades, **tag)
                    for field in (
                        "n",
                        "net",
                        "positive_to_loss",
                        "giveback",
                        "dd_cash",
                        "nav_back",
                        "max_total",
                        "max_single",
                    ):
                        same(total[field], first[field])
                    same(total["n"], len(tx))
                    same(total["net"], fsum(float(r["net"]) for r in tx))
                    same(first["stress"], fsum(float(r["stress"]) for r in tx))
                    same(
                        total["positive_to_loss"],
                        sum(seen(r) and float(r["net"]) < 0 for r in tx),
                    )
                    same(
                        total["giveback"],
                        fsum(
                            max(0, float(r["peak"]) - max(0, float(r["net"])))
                            for r in tx
                        ),
                    )
                    current = bank[v if v in ARMS else "pair_floor"]
                    for x in tx:
                        k = x["key"]
                        require(int(evidence[k]["positive"]) == 1)
                        if v in VETO:
                            require(int(masks[v][k]["admit"]) == 1)
                        e = current[k]
                        same(x["net"], realized(e, bp, False) * float(x["risk"]))
                        same(x["stress"], realized(e, bp) * float(x["risk"]))
                        same(x["exit_end"], e["exit_end"])
                    if v in ("union", "sync"):
                        hist = idx(pick(orig, variant=v, fee=bp), "start")
                        require(len(hist) == size == len(others) + 1)
                        for row in [first, *others]:
                            for field in (
                                "n",
                                "net",
                                "slots",
                                "max_single",
                                "max_total",
                                "cash_dd",
                                "cash_high",
                                "back",
                                "breaches",
                            ):
                                same(row[field], hist[row["start"]][field])
                        was = idx(pick(prior_tx, variant=v, fee=bp), "key")
                        require(idx(tx, "key").keys() == was.keys())
                        for x in tx:
                            for f in (
                                "entry_time",
                                "qty",
                                "entry",
                                "first",
                                "trim",
                                "net",
                            ):
                                same(x[f], was[x["key"]][f])
                        controls.append(
                            dict(
                                **tag,
                                sample=sample,
                                starts=size,
                                n=len(tx),
                                net=total["net"],
                            )
                        )
                    else:
                        matched = idx(pick(matches, **tag), "key")
                        require(matched.keys() == ctrl.keys())
                        for k, x in matched.items():
                            valid = v not in VETO or int(masks[v][k]["admit"])
                            same(x["eligible"], valid)
                            same(x["original"], ctrl[k]["net"])
                            same(
                                x["net"],
                                realized(current[k], bp, False) * float(ctrl[k]["risk"])
                                if valid
                                else 0.0,
                            )
                            same(x["delta"], float(x["net"]) - float(x["original"]))
                        same(
                            total["fixed"],
                            fsum(float(x["net"]) for x in matched.values()),
                        )
                    for side in ("all", "1", "-1"):
                        subset = tx if side == "all" else pick(tx, side=side)
                        diagnostics.append(
                            dict(**tag, sample=sample, side=side, **attribution(subset))
                        )

            for v in (*PAIRS, *VETO):
                tag = {"variant": v, "mode": mode}
                (total,) = pick(full, **tag, fee=14)
                for comp, old, led in (
                    ("union", "union", mode),
                    ("sync", "sync", mode),
                    ("legacy", "sync", "capped"),
                    ("floor", "pair_floor", mode),
                ):
                    if (
                        comp == "floor"
                        and v not in VETO
                        or comp == "legacy"
                        and mode == "capped"
                    ):
                        continue
                    past = {
                        (r["fee"], r["start"]): r
                        for r in pick(starts, variant=old, mode=led)
                    }
                    (base,) = pick(full, variant=old, mode=led, fee=14)
                    check = checks(
                        total,
                        pick(starts, **tag),
                        past,
                        base,
                        pick(series, **tag),
                        pick(full, **tag),
                        comp,
                    )
                    gates.append(dict(**tag, sample=sample, control=comp, **check))
    for title, rows in (
        ("gates", gates),
        ("diagnostics", diagnostics),
        ("controls", controls),
    ):
        export(dest / (title + ".csv"), rows)
    print(
        panel,
        len(gates),
        "comparisons",
        sum(x["passed"] for x in gates),
        "passed",
        flush=True,
    )


def run(root, pa50, paths, books, dest, expected=None):
    manifest()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ProcessPoolExecutor(max_workers=3) as workers,
    ):
        tasks = []
        for panel, src, prior, out, origins in inputs(root, dest, Path(temp)):
            tasks.append(
                workers.submit(
                    review,
                    panel,
                    src,
                    prior,
                    paths / panel,
                    books / panel,
                    pa50,
                    out,
                    origins,
                )
            )
        for task in tasks:
            task.result()
    if expected:
        require(inventory(dest) == inventory(expected))
        print("Equivalent audits")


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        raise SystemExit("pair_review.py PA48 PA50 PATHS ACCOUNTS DEST [EXPECTED]")
    run(*map(Path, sys.argv[1:]))
