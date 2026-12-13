"""Post-protocol check. Apply market depth after a confirmed simulated replacement."""

from math import fsum

from analog_study import account, depth_execution
from chain_check import verify_positions
from compare import export
from depth_extract import DELAYS
from entry_queue import Arrivals
from follow import ProbeDelay, lock_clock
from lock_audit import verify_book
from lock_depth import quotes
from session_study import MODES, QUEUE, STOCK, WINDOWS, select
from verify_minute import require, same


def joint(
    src, tape, db, out, *, modes=MODES, rules=QUEUE, selector=select, samples=STOCK
):
    shots = quotes(
        src / "depth.json",
        list(db.plans.values()),
        db.table,
        tape.meta,
        db.events,
        rules=modes,
        rollover=True,
    )
    lookup = {
        (k, m, l, t): z for (k, m, l), runs in shots.items() for t, z in runs.items()
    }
    lock = lock_clock(db.pending)
    delay = ProbeDelay([], None)
    delay.windows.update(db.windows)
    all_rows = []
    transactions = []
    compares = []
    for n in samples:
        bounds = getattr(db, "bounds", WINDOWS)[n]
        for label in rules:
            v = selector(db, n, label)
            for lag in DELAYS:
                for seed in range(30):
                    row = dict(sample=n, rule=label, lag=lag, seed=seed)
                    by_mode = {}
                    for mode in ("fifo", "swap"):
                        handler = Arrivals(
                            seed,
                            db.plans,
                            delay if mode == "swap" else None,
                            locks=lock,
                        )
                        execute, engines, ref = depth_execution(
                            tape, db, v, shots, 14, lag, modes, bounds, True
                        )
                        t, d, h, c, money, cash = account(
                            db,
                            tape,
                            v,
                            14,
                            bounds[0],
                            handler=handler,
                            execution=execute,
                            paired_depth=True,
                        )
                        _, _, _, risk = verify_positions(
                            t, ref, tape, db.series, 14, cash, bounds=bounds
                        )
                        log = []
                        for m, engine in engines.items():
                            subset = [r for r in t if v.modes[r["key"]] == m]
                            verify_book(d, subset, engine.log, lookup, m, lag)
                            log.extend(engine.log)
                        require(not c.get("pending_across_batches", 0))
                        by_mode[mode] = {x["key"]: x["net"] for x in t}
                        for r in t:
                            transactions.append(
                                dict(
                                    sample=n,
                                    rule=label,
                                    lag=lag,
                                    seed=seed,
                                    mode=mode,
                                    key=r["key"],
                                    qty=r["qty"],
                                    net=r["net"],
                                    entry=r["entry_time"],
                                    exit=r["exit_end"],
                                )
                            )
                        net = fsum(by_mode[mode].values())
                        same(net, fsum(x["change"] for x in cash))
                        row.update(
                            {
                                mode + "_" + k: z
                                for k, z in dict(
                                    net=net,
                                    debit=fsum(min(0, r["net"]) for r in t),
                                    drawdown=risk["dd_cash"],
                                    back=money["back"],
                                    n=len(t),
                                    stock=sum(r["market"] == "stock" for r in t),
                                    breaches=money["breaches"],
                                ).items()
                            }
                        )
                    statuses = {
                        r["key"]: r["status"] for r in log if r["leg"] == "entry"
                    }
                    confirmed = [
                        r for r in handler.events if r["outcome"] == "confirmed"
                    ]
                    count = 0
                    for r in confirmed:
                        old = by_mode["fifo"].get(r["old"])
                        new = by_mode["swap"].get(r["new"])
                        if new is not None:
                            count += 1
                            require(v.entries[r["new"]]["entry_time"] >= r["ack"])
                        require(r["old"] not in by_mode["swap"])
                        status = statuses.get(
                            r["new"], "filled" if new is not None else "not_executed"
                        )
                        compares.append(
                            dict(
                                sample=n,
                                rule=label,
                                lag=lag,
                                **r,
                                prior_net=old,
                                replacement_net=new,
                                book=status,
                            )
                        )
                    row.update(
                        delta=row["swap_net"] - row["fifo_net"],
                        requests=len(handler.events),
                        confirmed=len(confirmed),
                        converted=count,
                    )
                    all_rows.append(row)
    require(len(all_rows) == len(samples) * len(rules) * len(DELAYS) * 30)
    export(out / "joint.csv", all_rows)
    export(out / "joint_swaps.csv", compares)
    export(out / "joint_fills.csv", transactions)
