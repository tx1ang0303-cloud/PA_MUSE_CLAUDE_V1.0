"""Exploratory protection of settled profit. Never issue a larger reference order."""

import json
import sys
from collections import defaultdict
from hashlib import sha256
from itertools import pairwise
from math import fsum, isfinite
from pathlib import Path

from analog_study import cost
from analog_study import run as allocate
from attempt_run import inventory
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import validate, verify_positions
from chain_study import FloorBudget, iso
from clock_study import POOLS, choose, features, joint, manifest
from compare import export, loadcsv
from context_checks import realized
from edge_budget import shock_rate
from pair_review import idx, pick
from probe_study import COSTS
from protect_study import cap_request
from recent_inputs import END
from room_transfer import ORIGINS
from step_study import origin
from verify_minute import require, same
from window_verify import amounts

POLICIES = ("original", "ramp", "one_r", "first_gain")


def verify_plan():
    manifest()
    raw = (
        Path(__file__)
        .with_name("clock57_extra.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "4cd0df640cb046c87f56a0a7d219d62df9d489d829debd60bdbcda956f227ed1"
    )


def floor_at(peak, mode):
    if mode not in POLICIES or not isfinite(peak) or peak < 500:
        raise ValueError("bad floor state")
    gain = peak - 500
    if (
        gain >= 2.5
        or mode == "first_gain"
        and gain > 0
        or mode == "one_r"
        and gain >= 1.25
    ):
        return 500 + gain / 2
    return 493.75 + (3 * gain if mode == "ramp" else 0)


class Settled(FloorBudget):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.caps = {}

    def restrict(self, t, block, held, limits, cash):
        base = super().restrict(t, block, held, limits, cash)
        r = self.rows[-1]
        target = floor_at(self.peak, self.mode)
        require(target >= self.floor())
        available = max(0.0, cash - target - r["risk"])
        each = min(r["per_slot"], available / r["slots"]) if r["slots"] else 0.0
        self.caps[t] = (target, each)
        if self.mode == "original":
            return base
        return {p.key: min(base[p.key], each / shock_rate(p, 0.02)) for p in block}


def independent(peak, mode):
    old = (peak + 500) / 2 if peak >= 502.50 else 493.75
    if mode == "ramp" and peak < 502.5:
        return 501.25 - 3 * (502.5 - peak)
    if mode == "first_gain" and peak > 500 or mode == "one_r" and peak >= 501.25:
        return (peak + 500) / 2
    return old


def account(db, tape, seq, entries, fee, start, mode, reference):
    budget = Settled(mode)
    journal = Journal(tape, db.series, fee)
    caps = (
        db.caps
        if reference is None
        else {p.key: cap_request(p, db.caps[p.key], reference.get(p.key)) for p in seq}
    )
    trades, bids, history, counts = allocate(
        seq,
        tape.meta,
        caps,
        db.guards,
        db.pending,
        cost(entries, fee),
        shock=True,
        budget=budget,
        journal=journal,
    )
    money = validate(
        trades, bids, history, budget, journal.entries, db.plans, tape.meta, "floor"
    )
    require(
        counts["peak_slots"] <= 5
        and money["max_single"] <= 0.002500001
        and money["max_total"] <= 0.012500001
        and not counts.get("pending_across_batches", 0)
    )
    reservations = {}
    charges = defaultdict(float)
    for b in bids:
        k = b["key"]
        t = b["signal"]
        if reference is not None:
            when, amount, qty = reference[k]
            require(t == when and b["margin"] <= amount and b["qty"] <= qty)
        reservations[k] = (t, b["margin"], b["qty"])
        p = db.plans[k]
        risk = amounts(b, p, tape.meta[p.symbol])[-1]
        require(risk <= budget.caps[t][1] + 1e-8)
        charges[t] += risk
    require(len(bids) == len(reservations))
    for b in budget.rows:
        target = independent(b["peak"], mode)
        same(target, budget.caps[b["time"]][0])
        require(charges[b["time"]] <= max(0.0, b["cash"] - b["risk"] - target) + 1e-8)
    t, nav, peaks, risk = verify_positions(
        trades, entries, tape, db.series, fee, journal.entries, bounds=(start, END)
    )
    tx = idx(trades, "key")
    give = fsum(max(0.0, p["peak"] - max(0.0, tx[p["key"]]["net"])) for p in peaks)
    brakes = sum(b["cash"] + 1e-8 < independent(b["peak"], mode) for b in budget.values)
    v = dict(
        n=len(trades),
        orders=len(bids),
        slots=counts["peak_slots"],
        net=fsum(x["net"] for x in trades),
        stress=fsum(realized(entries[x["key"]], fee) * x["risk"] for x in trades),
        worst=min([0.0] + [x["net"] for x in trades]),
        debit=fsum(min(0, x["net"]) for x in trades),
        first=sum(bool(x["first"]) for x in trades),
        second=sum(x["reason"] in ("target", "gap_target") for x in trades),
        giveback=give,
        nav_back=float(nav.max() - nav[-1]),
        crossings=brakes,
        protected=independent(budget.peak, mode),
        **risk,
        **money,
    )
    same(v["net"], nav[-1] - 500)
    return v, tx, reservations, t, nav


def run(root, folder, trial, dest, expected=None):
    verify_plan()
    dest.mkdir()
    db = joint(root, folder)
    flags = features(root, folder)
    bank = json.loads((trial / "exits.json").read_text())
    tables = defaultdict(list)
    with StudyTape(root) as tape:
        for pool in POOLS:
            starts, _ = origin("both", pool, ORIGINS)
            saved = loadcsv(trial / pool / "starts.csv")
            keys = choose(flags, pool)
            for arm in ("ny", "shared", "adapted"):
                for fee in COSTS:
                    for i, start in enumerate(starts):
                        seq = [
                            p
                            for k, p in db.plans.items()
                            if k in keys[arm] and p.end >= start
                        ]
                        reference = None
                        for mode in POLICIES:
                            tag = {
                                "variant": arm,
                                "sample": pool,
                                "fee": fee,
                                "policy": mode,
                            }
                            v, tx, bids, t, nav = account(
                                db, tape, seq, bank, fee, start, mode, reference
                            )
                            if mode == "original":
                                (ref,) = pick(
                                    saved, variant=arm, fee=fee, start=iso(start)
                                )
                                for k in (
                                    "n",
                                    "orders",
                                    "slots",
                                    "net",
                                    "stress",
                                    "giveback",
                                    "nav_back",
                                    "cash_high",
                                    "back",
                                    "dd_cash",
                                    "max_single",
                                    "max_total",
                                    "positive_to_loss",
                                ):
                                    same(ref[k], v[k])
                                reference = bids
                                base = tx
                                old = v
                            require(tx.keys() <= base.keys())
                            for k, x in tx.items():
                                require(
                                    x["qty"] <= base[k]["qty"]
                                    and x["net"] >= min(0.0, base[k]["net"]) - 1e-8
                                )
                                same(
                                    x["net"] / x["qty"], base[k]["net"] / base[k]["qty"]
                                )
                            missed = base.keys() - tx.keys()
                            saved_loss = v["debit"] - old["debit"]
                            upside = old["net"] - v["net"] + saved_loss
                            require(min(saved_loss, upside) >= -1e-8)
                            tables["restarts"].append(
                                dict(
                                    **tag,
                                    start=iso(start),
                                    missed=len(missed),
                                    reduced=sum(
                                        tx[k]["qty"] < base[k]["qty"] for k in tx
                                    ),
                                    saved=saved_loss,
                                    forgone=upside,
                                    **v,
                                )
                            )
                            if i:
                                continue
                            if pool != "recent" and fee == 14:
                                for a, b in pairwise(ORIGINS):
                                    tables["monthly"].append(
                                        dict(
                                            **tag,
                                            start=iso(a),
                                            n=sum(
                                                a <= x["entry_time"] < b
                                                for x in tx.values()
                                            ),
                                            net=float(
                                                nav[t <= b][-1] - nav[t <= a][-1]
                                            ),
                                        )
                                    )
                            for k, y in base.items():
                                x = tx.get(k, {})
                                tables["orders"].append(
                                    dict(
                                        **tag,
                                        key=k,
                                        start=y["entry_time"],
                                        old_qty=y["qty"],
                                        qty=x.get("qty", 0),
                                        prior=y["net"],
                                        net=x.get("net", 0),
                                    )
                                )
    for name, rows in sorted(tables.items()):
        export(dest / (name + ".csv"), rows)
        print(name, len(rows), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
