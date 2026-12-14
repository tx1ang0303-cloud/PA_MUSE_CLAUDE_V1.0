"""Offline account replays. Each rule sizes from its own marked balance."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from cluster89_post import Context
from compare import export
from peers86_signal import concentration
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_trade import ARMS, SIGNALS, Levels, check, simulate
from triangle88_extra import split
from triangle88_run import panels
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import orders
from wave71_rank import midnight
from wave71_run import stats


def select(ctx, w, ideas, lo, hi):
    streams = split(ideas)

    class Unused:
        def compare(self, p, q):
            return 0, None

    # tandem alone uses peer count, never correlation
    streams["tandem"] = ctx.select(w, ideas, Unused(), lo, hi)["tandem"]
    return {k: streams[k] for k in SIGNALS}


def totals(b):
    days = defaultdict(float)
    for z in b.trades:
        days[midnight(z["start"])] += z["net"]
    r, m = stats(b)
    r.update(concentration(b.trades))
    z = b.trades
    r.update(
        ex2=sum(sorted(days.values(), reverse=True)[2:]),
        partial_win=sum(v["profit"] for v in z),
        partial_loss=sum(v["profit"] and v["net"] < -1e-8 for v in z),
        count_early=sum(v["trim"] in ("one", "pivot", "brake") for v in z),
        count_third=sum(bool(v["quarter"]) for v in z),
        gained=sum(v["gain"] for v in z),
        retained=-sum(v["change"] for v in z),
    )
    return r, m


def trial(parent, additional, dest, pool):
    check()
    dest.mkdir()
    ctx = Context()
    tabs = defaultdict(list)
    for w, raw, d, specs, ideas, lo, hi, modes in panels(parent, additional, pool):
        levels = Levels(raw)
        streams = select(ctx, w, ideas, lo, hi)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            for signal, ps in streams.items():
                for arm in ARMS:
                    b = simulate(ps, d, specs, rates, lo, hi, kw, arm, levels, True)
                    h = {
                        "pool": pool,
                        "window": w,
                        "mode": mode,
                        "signal": signal,
                        "arm": arm,
                    }
                    r, m = totals(b)
                    tabs["accounts"].append({**h, **r})
                    tabs["months"].extend(
                        dict(**h, month=k, net=v) for k, v in m.items()
                    )
                    tabs["trades"].extend({**h, **v} for v in b.trades)
                    if w in ("full", "recent"):
                        tabs["days"].extend({**h, **v} for v in b.days)
                    log = [strings(r) for r in b.log]
                    checked_decisions(
                        [strings(z) for z in b.decisions.values()],
                        log,
                        {(p.s, p.t): p for p in ps},
                        kw,
                        d,
                        hi,
                    )
                    orders(log, len(b.trades))
                    if "minute" in mode:
                        require(not b.reasons["gap"] and not r["gaps"])
                    tabs["orders"].extend(
                        {**h, "base": "", "nominal": "", "risk": "", "reserve": "", **v}
                        for v in b.log
                    )
                    tabs["decisions"].extend({**h, **v} for v in b.decisions.values())
        print(pool, w, flush=True)
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()})


def main(parent, additional, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        pools = (*POOLS, "paired")
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=4) as jobs:
            tasks = [
                jobs.submit(trial, parent, additional, folder, pool)
                for pool, folder in zip(pools, dirs)
            ]
            for task in tasks:
                task.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as f:
                for i, d in enumerate(dirs):
                    if d.name == "paired" and name == "days.csv":
                        require(not (d / name).exists())
                        continue
                    with (d / name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(z.readline() == header)
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
