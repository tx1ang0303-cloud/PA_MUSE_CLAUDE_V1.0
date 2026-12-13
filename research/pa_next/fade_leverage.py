"""Static sizes on a frozen tape. Diagnostic only. No broker, routing, or liquidation claim."""

import json
import sys
from decimal import ROUND_FLOOR
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from chain_check import verify_positions
from compare import export, loadcsv
from context_checks import realized
from edge_budget import shock_rate
from fade_study import BASE, manifest
from opening_paths import read
from pair_review import pick
from probe_study import COSTS
from recent_inputs import END, SHIFT
from room_mixed import combine
from room_transfer import ORIGINS
from verify_minute import require, same

GRID = (1, 2, 3, 5, 10, 20, 30, 50, 100)


def quantity(qty, lot, lever, anchor):
    if (
        lever not in GRID
        or anchor not in (0, 1, 20)
        or lever < anchor
        or min(D(str(qty)), D(str(lot))) <= 0
    ):
        raise ValueError("bad scenario")
    original, increment = D(str(qty)), 2 * D(str(lot))
    require(original % increment == 0)
    if anchor == 0:
        return float(original)
    lots = (original * lever / (anchor * increment)).to_integral_value(
        rounding=ROUND_FLOOR
    )
    return float(lots * increment)


def observed(tape, e):
    """Gross adverse movement. Exclude ambiguous minutes and any residual position."""
    a, _ = tape.prices("range", e["symbol"])
    start = e["entry_time"]
    sale = e["first"] or e["trim"]
    stop = sale or e["exit_end"] - 60
    i, j = a[:, 0].searchsorted([start + 60, stop])
    segment = a[i:j]
    side = e["side"]
    prices = segment[segment[:, 5] > 0, 3 if side == 1 else 2]
    full = max(0.0, max(side * (e["entry"] - prices) / e["entry"], default=0.0))
    last = 0.0 if sale else side * (e["entry"] - e["final_px"]) / e["entry"]
    return full, max(full, last)


def evaluate(db, tape, lookup, rows, fee, start, lever, anchor):
    scaled = []
    info = []
    for x in rows:
        k = x["key"]
        e = lookup[k]
        p = db.plans[k]
        meta = tape.meta[p.symbol]
        qty = quantity(x["qty"], meta["lotSz"], lever, anchor)
        require(qty >= 2 * float(meta["minSz"]))
        factor = qty / float(x["qty"])
        risk = float(x["risk"]) * factor
        net = realized(e, fee, False) * risk
        same(net, float(x["net"]) * factor)
        units = qty * float(meta["ctVal"])
        signed = p.side
        amount = units * e["entry"]
        collateral = amount / lever
        intended = float(x["margin"]) * factor
        impact = shock_rate(p, 0.02) * intended
        stop = e["initial_stop"]
        raw = units * signed * (e["entry"] - stop)
        adverse = stop - 0.02 * e["entry"] * signed
        need = units * (
            abs(e["entry"] - adverse)
            + 0.0019 * (e["entry"] + adverse)
            + 0.01 * e["entry"]
        )
        # Frozen PA53 risk uses the adverse entry cap. The collateral test uses actual fill.
        require(impact > 0 and need > raw > 0)
        full, through_exit = observed(tape, dict(e, symbol=p.symbol, side=signed))
        scaled.append(dict(e, qty=qty, net=net, risk=risk))
        info.append(
            {
                "key": k,
                "qty": qty,
                "symbol": p.symbol,
                "entry_time": e["entry_time"],
                "side": signed,
                "entry": e["entry"],
                "stop": stop,
                "full_pct": 100 * full,
                "incl_fill_pct": 100 * through_exit,
                "full_flag": int(full > 1 / lever),
                "fill_flag": int(through_exit > 1 / lever),
                "original": float(x["qty"]),
                "factor": factor,
                "notional": amount,
                "collateral": collateral,
                "raw_stop": raw,
                "pressure": impact,
                "requirement": need,
                "buffer": collateral - need,
                "net": net,
            }
        )
    _, _, peaks, risk = verify_positions(
        scaled, lookup, tape, db.series, fee, [], bounds=(start, END)
    )
    net = fsum(x["net"] for x in scaled)
    left = sorted(x["net"] for x in scaled)
    result = {
        "n": len(rows),
        "net": net,
        "pct": net / 5,
        "draw": risk["dd_cash"],
        "dd_pct": risk["dd"] * 100,
        "worst": min(0.0, min(left)),
        "less_two": fsum(left[:-2]),
        "giveback": fsum(max(0, x["peak"] - max(0, x["net"])) for x in peaks),
        "flips": risk["positive_to_loss"],
        "peak_amount": max(x["notional"] for x in info),
        "largest_margin": max(x["collateral"] for x in info),
        "full_flag": sum(x["full_flag"] for x in info),
        "fill_flag": sum(x["fill_flag"] for x in info),
        "pure_stop_short": sum(x["raw_stop"] > x["collateral"] for x in info),
        "short": sum(x["buffer"] < 0 for x in info),
        "worst_buffer": min(x["buffer"] for x in info),
        "over_initial": sum(x["pressure"] > 1.25 + 1e-8 for x in info),
        "max_shock": max(x["pressure"] for x in info),
        "stressed": fsum(realized(x, fee) * x["risk"] for x in scaled),
        "raised": sum(x["factor"] > 1 for x in info),
    }
    return result, info


def inspect(root, dest, expected=None):
    manifest()
    dest.mkdir()
    data = root / "inputs" / "pa48"
    db = read(data / "combined")
    bank = json.loads((root / "sweep" / "combined" / "paths53.json").read_text())[BASE]
    summary = []
    detail = []
    with TemporaryDirectory() as tmp:
        combine(data / "source", data / "transfer", Path(tmp))
        with StudyTape(Path(tmp)) as tape:
            for pool in ("primary", "recent", "reserve"):
                source = root / "run" / "combined" / "both" / pool
                for fee in COSTS:
                    tag = {"fee": fee, "variant": BASE, "ledger": "solo"}
                    (ref,) = pick(loadcsv(source / "accounts.csv"), **tag)
                    rows = pick(loadcsv(source / "trades.csv"), **tag)
                    for anchor in (0, 1, 20):
                        for lev in GRID:
                            if lev < anchor:
                                continue
                            idx = {
                                "sample": pool,
                                "fee": fee,
                                "anchor": anchor,
                                "lever": lev,
                            }
                            result, details = evaluate(
                                db,
                                tape,
                                bank,
                                rows,
                                fee,
                                SHIFT if pool == "recent" else ORIGINS[0],
                                lev,
                                anchor,
                            )
                            if anchor in (0, 1, lev):
                                factor = lev if anchor == 1 else 1
                                for label, key in (
                                    ("net", "net"),
                                    ("draw", "dd_cash"),
                                    ("worst", "worst"),
                                    ("giveback", "giveback"),
                                    ("stressed", "extra_stop"),
                                ):
                                    same(result[label], float(ref[key]) * factor)
                            summary.append(dict(**idx, **result))
                            detail.extend(dict(**idx, **z) for z in details)
    export(dest / "scenarios.csv", summary)
    export(dest / "amounts.csv", detail)
    print(len(summary), len(detail), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    inspect(*map(Path, sys.argv[1:]))
