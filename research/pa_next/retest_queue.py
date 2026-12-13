"""Shadow only. Pair identical order arrival permutations under the stricter old queue."""

import json
from dataclasses import asdict
from pathlib import Path

from balance_study import StudyTape
from chain_check import verify_positions
from compare import export, loadcsv
from entry_audit import queue
from entry_queue import Arrivals
from follow import ProbeDelay, lock_clock
from follow_verify import conversion
from payoff_study import ranking
from retest_source import DATES
from retest_study import book, policy
from safety import exposure
from verify_minute import require
from window_costs import concentration
from window_order import Pending

LABELS = ("all", "flag", "select")


def prepare(folder):
    choices = {r["key"]: r for r in loadcsv(folder / "watch.csv")}
    plans = {k: ranking(r, "floor") for k, r in choices.items()}
    caps = {k: float(r["cap"]) for k, r in choices.items()}
    guards = {(p.end, *exposure(p.market, p.symbol, p.side)): 2 for p in plans.values()}
    events = json.loads((folder / "events.json").read_text())
    states = {False: {}, True: {}}
    for r in loadcsv(folder / "clocks.csv"):
        if r["mode"] == "protected":
            continue
        states[r["mode"] == "confirmed"][r["key"]] = Pending(
            r["reason"],
            int(r["release"]),
            float(r["cap"]),
            0,
            int(r["hit"]),
            int(r["adverse"]),
        )
    return choices, plans, caps, guards, events, states


def paired(n, src, folder, out):
    data = prepare(folder)
    plans = data[1]
    periods = dict.fromkeys(plans, n)
    out.mkdir(parents=True)
    with StudyTape(src) as tape:
        delay = ProbeDelay([], None)
        for p in plans.values():
            z, _ = tape.prices(n, p.symbol)
            i, j = z[:, 0].searchsorted([p.end - 900, p.expiry])
            delay.windows[p.key] = z[i:j]
        lock = lock_clock(data[-1][False])
        conversions = {}
        for label in LABELS:
            seq, entries, pending = policy(label, data)
            pairs, attempts, fills = [], [], []
            for seed in range(30):
                r = dict(seed=seed)
                for mode in ("fifo", "swap"):
                    handler = Arrivals(
                        seed, plans, delay if mode == "swap" else None, locks=lock
                    )
                    t, _, _, c, cash, records = book(
                        n, tape, data, seq, entries, pending, 14, handler
                    )
                    _, _, _, risk = verify_positions(
                        t, entries, tape, periods, 14, records, bounds=DATES[n]
                    )
                    basic = concentration(t)
                    for k, v in dict(
                        n=basic["n"],
                        net=basic["net"],
                        debit=basic["debit"],
                        dd=risk["dd"],
                        back=cash["back"],
                        slots=c["peak_slots"],
                        risk=cash["max_total"],
                        breaches=cash["breaches"],
                    ).items():
                        r[mode + "_" + k] = v
                    if mode == "swap":
                        for k in ("requests", "confirmed", "missed", "uncertain"):
                            r[k] = c.get(k, 0)
                        attempts.extend(handler.events)
                    fills.extend(
                        dict(
                            seed=seed,
                            mode=mode,
                            key=x["key"],
                            net=x["net"],
                            qty=x["qty"],
                            end=x["exit_end"],
                        )
                        for x in t
                    )
                    require(not c.get("pending_across_batches"))
                r["delta"] = r["swap_net"] - r["fifo_net"]
                pairs.append(r)
            for tag, values in (
                ("paired", pairs),
                ("requests", attempts),
                ("fills", fills),
            ):
                export(out / (label + "_" + tag + ".csv"), values)
            conversions[label] = conversion(
                attempts, fills, {k: asdict(v) for k, v in pending.items()}, entries
            )
            print(n, label, len(attempts), conversions[label]["filled"], flush=True)
    checks = queue(out, {}, labels=LABELS)
    for name, x in checks.items():
        x["conversion"] = conversions[name]
        x["accepted"] = bool(x["screen"] and conversions[name]["filled"] > 0)
    (out / "check.json").write_text(json.dumps(checks, indent=1, allow_nan=False))


if __name__ == "__main__":
    import sys

    src, dest, *names = sys.argv[1:]
    for n in names or DATES:
        paired(n, Path(src), Path(dest) / n, Path(dest) / (n + "_queue"))
