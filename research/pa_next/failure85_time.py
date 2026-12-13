"""Counterfactual at unchanged clock fills, plus independently rebooked accounts."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from channel82_run import record
from compare import export
from early83_run import compare
from failure85_focus import ARMS, TIMED, admit, validate
from failure85_focus import simulate as timing
from failure85_run import panels
from failure85_signal import Handling, Position, simulate
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close


def replay(p, r, rule, tick, tape, rates, hi):
    h = Position(p, rule, tick, tuple(r[k] for k in ("lots", "u", "risk", "nominal")))
    begin = p.t + rule.delay
    j = tape[:, 0].searchsorted(begin)
    for t in range(begin, hi, rule.bar):
        row = None
        if j < len(tape) and tape[j, 0] == t:
            row = tape[j]
            j += 1
        h.step(t, row, rates.get(t, 0), t + rule.bar == hi)
        if h.tag:
            break
    require(r["start"] == h.start)
    close(r["fill"], h.e)
    return h.ledger()


def frozen(k, ps, records, alerts, data, specs, rates, hi, kw):
    flags = frozenset((p.s, p.t) for p in ps if p.flag)
    half = Handling(route="either", variant="half", flags=flags, alerts=alerts, **kw)
    clock = Handling(route="either", variant="clock", flags=flags, **kw)
    sources = {(p.s, p.t): p for p in ps}
    for r in records:
        s = r["s"]
        p = sources[s, r["t"]]
        args = float(specs[s]["tickSz"]), data[s][0], rates[s], hi
        old = replay(p, r, clock, *args)
        for field in ("net", "fees", "funding", "back", "exit", "end", "part"):
            close(old[field], r[field])
        z = replay(p, r, half, *args)
        yield dict(
            **k,
            s=s,
            m=p.m,
            side=p.side,
            t=p.t,
            start=r["start"],
            fill=r["fill"],
            lots=r["lots"],
            stop=p.stop,
            level=p.level,
            signal=z["intervene"],
            kind=r["tag"],
            old_end=r["end"],
            new_end=z["end"],
            tag=z["tag"],
            old=r["net"],
            new=z["net"],
            change=z["net"] - r["net"],
            old_back=r["back"],
            new_back=z["back"],
            half_price=z["partial"],
            **{
                name: int(
                    bool(z["intervene"]) and admit(name, r["start"], z["intervene"])
                )
                for name in TIMED
            },
        )


def trial(parent, additional, dest, pool):
    validate()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        ps = all_plans.parents
        alerts = all_plans.triggers("half")
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            ref = {}
            for arm in ARMS:
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                if arm in TIMED:
                    b = timing(ps, alerts, d, specs, rates, arm, lo, hi, kw)
                else:
                    b = simulate(
                        ps, all_plans.triggers(arm), d, specs, rates, arm, lo, hi, kw
                    )
                if arm == "clock":
                    tabs["fixed"].extend(
                        frozen(k, ps, b.trades, alerts, d, specs, rates, hi, kw)
                    )
                if "minute" in mode:
                    require(
                        not b.reasons["gap"] and not any(r["gaps"] for r in b.trades)
                    )
                record(tabs, k, b, d, lo, hi)
                z = [r for r in b.trades if r["intervene"]]
                tabs["accounts"][-1].update(
                    watched=sum(bool(r["alert"]) for r in b.trades),
                    acted=len(z),
                    acted_net=sum(r["net"] for r in z),
                    expires=b.reasons["expiry"],
                    refused=b.reasons["budget"],
                    bad=b.reasons["invalid"],
                    held=b.reasons["held"],
                )
                for name, prior in ref.items():
                    tabs["changes"].extend(
                        dict(**k, against=name, **v) for v in compare(prior, b.trades)
                    )
                if arm in ("guard", "clock"):
                    ref[arm] = b.trades
        print(pool, w, list(modes), flush=True)
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(parent, additional, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            tasks = [
                jobs.submit(trial, parent, additional, folder, pool)
                for pool, folder in zip(POOLS, dirs)
            ]
            for task in tasks:
                task.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as f:
                for i, d in enumerate(dirs):
                    with (d / name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(z.readline() == header)
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
