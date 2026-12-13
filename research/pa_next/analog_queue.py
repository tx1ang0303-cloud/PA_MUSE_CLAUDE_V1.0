"""Shadow only. Pair identical order arrival permutations under the stricter old queue."""

import json
from dataclasses import asdict
from pathlib import Path

from analog import NAMES, QUEUE
from analog_study import BOUNDS, account, calibrate, collect, select
from balance_study import StudyTape
from chain_check import verify_positions
from compare import export
from entry_audit import queue
from entry_queue import Arrivals
from follow import ProbeDelay, lock_clock
from follow_verify import conversion
from verify_minute import require
from window_costs import concentration


def compare(n, tape, db, out, *, rules=QUEUE, selector=None):
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()))
    plans = db.plans
    bounds = getattr(db, "bounds", BOUNDS)[n]
    delay = ProbeDelay([], None)
    delay.windows.update(db.windows)
    pending = db.pending
    lock = lock_clock(pending)
    conversions = {}
    for label in rules:
        v = (
            selector(db, n, label)
            if selector
            else select(
                db, n, "adaptive" if label.lower().endswith("adaptive") else "union"
            )
        )
        pairs, attempts, fills = [], [], []
        for seed in range(30):
            r = dict(seed=seed)
            for mode in ("fifo", "swap"):
                use = mode == "swap"
                handler = Arrivals(
                    seed,
                    plans,
                    delay if use else None,
                    locks=lock,
                    forecasts=v.grades
                    if use and label != "union" and not selector
                    else None,
                    projected_cap=use and not selector and label.startswith("sized"),
                )
                t, _, _, c, cash, records = account(
                    db, tape, v, 14, bounds[0], handler=handler
                )
                _, _, _, risk = verify_positions(
                    t, v.entries, tape, db.series, 14, records, bounds=bounds
                )
                basic = concentration(t)
                for k, value in dict(
                    n=basic["n"],
                    net=basic["net"],
                    debit=basic["debit"],
                    dd=risk["dd"],
                    back=cash["back"],
                    slots=c["peak_slots"],
                    risk=cash["max_total"],
                    breaches=cash["breaches"],
                ).items():
                    r[mode + "_" + k] = value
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
            attempts,
            fills,
            {k: asdict(z) for k, z in getattr(v, "pending", pending).items()},
            v.entries,
        )
        print(n, label, len(attempts), conversions[label]["filled"], flush=True)
    checks = queue(out, {}, labels=rules)
    for name, x in checks.items():
        x["conversion"] = conversions[name]
        x["accepted"] = bool(x["screen"] and conversions[name]["filled"] > 0)
    (out / "check.json").write_text(json.dumps(checks, indent=1, allow_nan=False))


if __name__ == "__main__":
    import sys

    src, dest, *names = sys.argv[1:]
    with StudyTape(Path(src)) as tape:
        db = collect(Path(src), tape)
        calibrate(db)
        for n in names or NAMES:
            compare(n, tape, db, Path(dest) / (n + "_queue"))
