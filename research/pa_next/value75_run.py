"""Cold start each account. Measure removed winners and losers before reallocating."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from floor72_run import MAIN, MINUTE, STANDARD
from follow73_run import metrics
from follow73_trade import Follow, Timer
from swing74_data import EXTRA, extra
from swing74_run import attribution, delta, details
from trend70_data import JOIN, START, day
from trend70_run import PERIODS
from value75_minute import minutes
from value75_more import ARMS, archives, check, keep
from value75_panel import POOLS, panel
from value75_signals import build
from verify_minute import require
from wave71_book import run
from wave71_history import WINDOWS, archive


def batches(root, additional, sample):
    data, specs, ranks = panel(root, additional, sample)
    plans = build(data, specs, ranks)
    for w, (lo, hi) in PERIODS.items():
        yield w, plans, data, specs, lo, hi, MAIN
    if sample == "original":
        for name in [*WINDOWS, *EXTRA]:
            if name in WINDOWS:
                start, end, *_ = WINDOWS[name]
                lo, hi = day(start), day(end)
                d, r = archive(root / "parent/pa71/history", name, specs)
            else:
                d, r, lo, hi = extra(root / "extra", specs, name)
            yield name, build(d, specs, r, lo, hi), d, specs, lo, hi, STANDARD
    if sample == "outside":
        for name, d, r, lo, hi in archives(additional, specs):
            yield name, build(d, specs, r, lo, hi), d, specs, lo, hi, STANDARD
    yield "common", plans, data, specs, START, JOIN, STANDARD
    yield "common", plans, minutes(additional, data, plans), specs, START, JOIN, MINUTE


def changes(old, now, allowed):
    def identity(r):
        return (r["s"], r["origin"], r["side"])

    filtered = [r for r in old if identity(r) not in allowed]
    pairs = list(delta(old, now))
    lost = [r for r in filtered if r["net"] < 0]
    wins = [r for r in filtered if r["net"] > 0]
    info = attribution(pairs)
    avoided = sum(-r["net"] for r in lost)
    forgone = sum(r["net"] for r in wins)
    info.update(
        filtered=len(filtered),
        blocked_loss=len(lost),
        avoided=avoided,
        blocked_win=len(wins),
        forgone=forgone,
        fixed_gain=avoided - forgone,
        other=info["gain"] + forgone - avoided,
        new_loss=sum(r["new"] < -1e-8 for r in pairs if r["group"] == "added"),
    )
    for r in pairs:
        r["excluded"] = int(identity(r) not in allowed)
        require(not r["excluded"] or r["group"] == "omitted")
    return pairs, info


def simulate(root, additional, dest, selected):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    for sample in (selected,):
        for w, ps, data, specs, lo, hi, modes in batches(root, additional, sample):
            rates = {s: dict(f) for s, (_, f) in data.items()}
            if w == "full" or w in WINDOWS or w in EXTRA:
                tabs["ideas"].extend(
                    dict(pool=sample, window=w, **asdict(p)) for p in ps
                )
            for mode, opts in modes.items():
                for arm in ARMS:
                    k = {"pool": sample, "window": w, "mode": mode, "arm": arm}
                    plans = [p for p in ps if lo <= p.t < hi and keep(p, arm)]
                    rule = Timer(arm="extend", **opts)
                    b = run(plans, data, specs, rates, rule, lo, hi, trade_type=Follow)
                    totals, months = metrics(b)
                    tabs["accounts"].append(
                        {
                            **k,
                            "names": len(data),
                            **totals,
                            **details(b, lo, hi),
                            "gap_pending": b.reasons["gap"],
                        }
                    )
                    tabs["months"].extend(
                        dict(**k, month=m, net=v) for m, v in months.items()
                    )
                    tabs["trades"].extend({**k, **r} for r in b.trades)
                    tabs["orders"].extend(
                        {**k, "base": "", "nominal": "", "risk": "", "reserve": "", **z}
                        for z in b.log
                    )
                    if w in ("full", "recent"):
                        tabs["days"].extend({**k, **r} for r in b.days)
                    if arm == "ref":
                        baseline = b.trades
                        continue
                    pairs, impact = changes(
                        baseline, b.trades, {p.identity for p in plans}
                    )
                    tabs["pairs"].extend({**k, **v} for v in pairs)
                    tabs["impact"].append({**k, **impact})
            print(sample, w, list(modes), flush=True)
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()})


def main(root, additional, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, folder, s)
                for s, folder in zip(POOLS, dirs)
            ]
            for future in check_tasks:
                future.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as out:
                for j, folder in enumerate(dirs):
                    with (folder / name).open("rb") as f:
                        if j == 0:
                            header = f.readline()
                            out.write(header)
                        else:
                            require(f.readline() == header)
                        shutil.copyfileobj(f, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
