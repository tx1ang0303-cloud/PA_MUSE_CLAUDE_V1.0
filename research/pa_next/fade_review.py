"""Independent signed fee, next-trade and prior-account reconciliation for PA54."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from fade_study import ARMS, BASE, manifest, scenarios
from legs_inputs import rates
from opening_paths import read
from pair_review import idx, pick
from probe_study import COSTS
from regime_study import replay
from slice_guard import Reference
from slice_review import check_path
from step_check import round_signed
from step_paths import choices, panels
from step_review import checks
from step_study import origin
from verify_minute import require, same


def schedule(p, row, tape, b):
    d = p.side
    a, f = tape.prices("range", p.symbol)
    tick = D(str(tape.meta[p.symbol]["tickSz"]))
    cash = rates(f, p.end)
    rec = Reference(p.key)
    require(
        replay(
            p,
            row,
            tape.meta,
            set(),
            a,
            cash,
            rule="reserve",
            overlay="staged",
            not_before=p.end,
            wait_minutes=15,
            take_bounce=True,
            trial=BASE,
            trace=rec,
        )
        == b
    )
    pay = {int(t): float(r) for t, r in cash}
    start, done = b["entry_time"], b["exit_end"]
    sale = b["first"] or b["trim"]
    bars = a[slice(*a[:, 0].searchsorted([start, done]))]
    tape54 = []
    E = d * D(str(b["entry"]))
    peak = D(0)
    booked = 0.0
    for t, op, hi, lo, c, v in bars[:-1]:
        t = int(t)
        if t > start:
            booked += d * op * pay.get(t, 0.0) * (0.5 if sale and t > sale else 1.0)
        if not v:
            continue
        stamp = t + 60
        left = 0.5 if sale and t >= sale else 1.0
        hour = stamp // 3600 * 3600
        rate = (
            max([0.0] + [d * pay.get(hour - i * 3600, 0.0) for i in range(8)])
            if stamp - hour >= 2700
            else 0.0
        )
        debit = D(str(max(0.0, booked) / left)) + D(str((left * p.entry * rate) / left))
        C = d * D(str(c))
        gain = C - E - D(".0014") * d * (C + E) - debit
        peak = max(peak, gain)
        hard = round_signed(
            (E * (1 + d * D(".0019")) + debit + D(str(p.entry)) * D(".0005"))
            / (1 - d * D(".0019")),
            tick,
            True,
        )
        fair = round_signed(
            (E * (1 + d * D(".0014")) + debit) / (1 - d * D(".0014")), tick, True
        )
        exact = round_signed(
            (E * (1 + d * D(".0019")) + debit) / (1 - d * D(".0024")), tick, True
        )
        half = 2 * C >= E + d * D(str(p.partial))
        tail = round_signed((hard + C) / 2, tick, True)
        tape54.append(
            (
                stamp,
                d * rec.closed[stamp],
                left,
                C - tick,
                fair,
                hard,
                exact,
                tail,
                half,
                2 * gain <= peak,
            )
        )
    return bars, tape54


def audit(p, b, e, tape, arm, bars, history):
    check_path(e, b, p, tape, arm)
    d = p.side
    end = e["exit_end"]
    require(
        end <= b["exit_end"]
        and e["first"] in (0, b["first"])
        and e["trim"] in (0, b["trim"])
    )
    delayed = arm in ("fade_delay", "fade_late")
    selective = arm in ("fade_joint", "fade_delay", "fade_select")
    safe = arm in ("fade_safe", "fade_late")
    armed = ""
    pending = None
    first = discard = 0
    moves = []
    raised = -float("inf")
    for t, ref, left, cap, fair, hard, exact, tail, half, pull in history:
        if t >= end:
            break
        ask = None
        if left < 1:
            if (
                b["first"]
                and arm in ("fade_joint", "fade_delay", "fade_tail")
                and max(tail, hard) <= cap
            ):
                ask = (t, "tail", tail)
        elif arm != "fade_tail" and fair <= cap:
            first = first or t
            level = exact if safe else fair
            if level <= cap:
                if not armed:
                    if arm == "fade_always":
                        armed = "always"
                    elif half and (safe or arm in ("fade_mid", "fade_mix")):
                        armed = "half"
                    elif (
                        first == t
                        and hard > cap
                        and (selective or arm in ("fade_thin", "fade_mix"))
                    ):
                        armed = "thin"
                    elif pull and (selective or arm == "fade_pull"):
                        armed = "pull"
                if armed:
                    ask = (t, armed, level)
        if delayed:
            pending, ask = ask, pending
        if ask:
            observed, reason, px = ask
            if px > cap or (left == 0.5) != (reason == "tail"):
                discard += 1
            elif float(px) > max(ref, raised):
                moves.append([observed, t, reason, d * float(px), d * max(ref, raised)])
                raised = float(px)
    require((first, discard, armed) == (e["first_clear"], e["discarded54"], e["armed"]))
    require(moves == e["adjusted"])
    final = (end - e["entry_time"]) // 60 - 1
    for _, active, _, level, _ in moves:
        window = bars[(active - e["entry_time"]) // 60 : final]
        if len(window):
            lows = window[window[:, 5] > 0, 3 if d > 0 else 2]
            require(all(d * lows > d * level))
    changed = end != b["exit_end"] or abs(e["net_r"] - b["net_r"]) > 1e-8
    if changed:
        require(moves and e["reason"] in ("gap_stop", "stop") and bars[final, 5] > 0)
        same(moves[-1][3], e["stop"])
        require(d * bars[final, 3 if d > 0 else 2] <= raised)
        same(d * e["final_px"], min(raised, d * bars[final, 1]))
    return int(changed)


def reconcile(old, tables):
    for name, field, keys in (
        (
            "accounts",
            "fee",
            "n orders net first second dd_cash worst positive_starts giveback positive_to_loss",
        ),
        (
            "trades",
            "key",
            "net qty entry_time entry peak stress first trim final_px exit_end",
        ),
        (
            "starts",
            "start",
            "n orders slots max_single max_total net stress dd_cash back nav_back positive_to_loss giveback",
        ),
    ):
        prior = loadcsv(old / (name + ".csv"))
        for fee in COSTS:
            tag = {"variant": BASE, "ledger": "solo", "fee": fee}
            a = idx(pick(prior, **tag), field)
            b = idx(pick(tables[name], **tag), field)
            require(a.keys() == b.keys())
            for k in a:
                for f in keys.split():
                    same(a[k][f], b[k][f])


def panel(name, src, prior, out, origins, signals, old, run):
    out.mkdir()
    db = read(prior)
    bank = json.loads((run / "paths54.json").read_text())
    flags = idx(loadcsv(signals / "signals52.csv"), "key")
    require(
        set(bank) == {BASE, *ARMS}
        and all(v.keys() == db.events["runner"].keys() for v in bank.values())
    )
    stats = {arm: {"n": 0, "moves": 0, "changed": 0} for arm in ARMS}
    with StudyTape(src) as tape:
        for key, b in bank[BASE].items():
            p = db.plans[key]
            bars, history = schedule(p, db.table[key], tape, b)
            for arm in ARMS:
                e = bank[arm][key]
                try:
                    changed = audit(p, b, e, tape, arm, bars, history)
                except Exception as exc:
                    raise AssertionError((name, key, arm, e["adjusted"][:3])) from exc
                stats[arm]["n"] += 1
                stats[arm]["changed"] += changed
                stats[arm]["moves"] += len(e["adjusted"])
    gates = []
    sensitivity = []
    for scope, pools in choices(name):
        for pool in pools:
            tables = {
                p.stem: loadcsv(p) for p in sorted((run / scope / pool).glob("*.csv"))
            }
            reconcile(old / scope / pool, tables)
            starts, _ = origin(scope, pool, origins)
            gates.extend(
                dict(scope=scope, sample=pool, **x)
                for x in checks(
                    tables,
                    bank,
                    pool,
                    starts,
                    flags,
                    scope,
                    controls=BASE,
                    experiments=scenarios,
                )
            )
            for row in tables["accounts"]:
                arm = row["variant"]
                tag = {k: row[k] for k in ("variant", "ledger", "fee")}
                tx = pick(tables["trades"], **tag)
                same(
                    row["extra_stop"],
                    fsum(float(x["net"]) - float(x["slip"]) for x in tx),
                )
                for x in tx:
                    cash, slip = float(x["net"]), float(x["slip"])
                    same(cash - slip, x["stress"])
                    sensitivity.append(
                        dict(
                            scope=scope,
                            sample=pool,
                            **tag,
                            key=x["key"],
                            symbol=x["symbol"],
                            net=cash,
                            perbp=slip / 5,
                            zero_at_bp=5 * cash / slip
                            if slip > 0 and cash >= 0
                            else "",
                            under5=int(0 <= cash < slip),
                            adjusted=len(bank[arm][x["key"]].get("adjusted", [])),
                        )
                    )
    export(out / "sensitivity.csv", sensitivity)
    export(out / "paths.csv", [dict(variant=k, **v) for k, v in stats.items()])
    export(out / "gates.csv", gates)
    print(
        name,
        len(gates),
        sum(int(x["passed"]) for x in gates),
        len(sensitivity),
        flush=True,
    )


def run(root, replay_dir, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=4) as w:
        jobs = [
            w.submit(
                panel,
                name,
                src,
                prior,
                out,
                origins,
                signals,
                root / "run" / name,
                replay_dir / name,
            )
            for name, src, prior, out, origins, signals in panels(
                root / "inputs", dest, Path(tmp)
            )
        ]
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
