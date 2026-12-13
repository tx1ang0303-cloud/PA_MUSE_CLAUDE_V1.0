"""Post-outcome diagnostic only. No import from the trading or simulation path."""

import sys
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path

from compare import export
from scale81_compare import read
from verify_minute import require
from wave71_audit import close

PANEL = ("pool", "entry_rule", "window", "mode")
FILL = ("s", "side", "t", "start", "fill", "lots")
ARMS = ("one_fast", "one_resume", "two_fast", "two_resume")
NAMES = {"guard", "one", *ARMS, *("shared_" + x for x in ARMS)}


def ix(row, fields=PANEL):
    return tuple(row[k] for k in fields)


def summarize(g, paths):
    require(len(paths) == int(g["fills"]))
    for series in paths.values():
        require(series.keys() == NAMES and all(isfinite(v) for v in series.values()))
    values = list(paths.values())
    start = fsum(x["guard"] for x in values)
    close(start, float(g["net"]))
    best = fsum(max(x.values()) for x in values)
    partial = fsum(max(x["one"], x["guard"]) for x in values)
    require(best >= partial >= start)
    return dict(
        {k: g[k] for k in PANEL},
        fills=len(values),
        base=start,
        partial=partial,
        ceiling=best,
        pct=best / 5,
        gain=best - start,
        add_gain=best - partial,
        improved=sum(max(x.values()) > x["guard"] + 1e-8 for x in values),
        still_lost=sum(max(x.values()) < 0 for x in values),
        fixed=sum(max(x.values()) - min(x.values()) < 1e-8 for x in values),
    )


def attribution(controls, rows, out):
    # These groups require future observations and MUST NOT be used for screening.
    result = []
    for k, g in controls.items():
        z = rows[k]
        require(len(z) == int(g["fills"]))
        for market in ("all", "stock", "crypto"):
            sample = [r for r in z if market == "all" or market == r["m"]]
            for stage in ("before", "first", "second"):
                selected = [
                    r
                    for r in sample
                    if (
                        "second"
                        if int(r["tp"])
                        else "first"
                        if int(r["be"])
                        else "before"
                    )
                    == stage
                ]
                row = dict(
                    {n: g[n] for n in PANEL},
                    market=market,
                    stage=stage,
                    fills=len(selected),
                    lost=sum(float(r["net"]) < 0 for r in selected),
                    timed=sum(r["tag"] == "time" for r in selected),
                    stopped=sum(r["tag"] in ("stop", "gap_stop") for r in selected),
                )
                for field in ("net", "gross", "fees", "funding", "back"):
                    row[field] = fsum(float(r[field]) for r in selected)
                close(row["net"], row["gross"] - row["fees"] - row["funding"])
                result.append(row)
            require(sum(r["fills"] for r in result[-3:]) == len(sample))
            expected = float(g["net" if market == "all" else market + "_net"])
            close(fsum(r["net"] for r in result[-3:]), expected)
    export(out / "stages.csv", result)


def ceiling(a, b, out):
    rows = defaultdict(list)
    groups = defaultdict(dict)
    controls = {ix(r): r for r in read(a, "accounts") if r["arm"] == "guard"}
    for r in read(a, "trades"):
        if r["arm"] != "guard":
            continue
        rows[ix(r)].append(r)
        items = groups[ix(r)]
        k = ix(r, FILL)
        require(k not in items)
        items[k] = {"guard": float(r["net"])}
    for folder, prefix in ((a, ""), (b, "shared_")):
        for r in read(folder, "paired"):
            path = groups[ix(r)][ix(r, FILL)]
            require(r["against"] == "guard" and r["end"] == r["old_end"])
            close(float(r["prior"]), path["guard"])
            net = float(r["net"])
            close(net - path["guard"], float(r["gain"]))
            if prefix and r["arm"] == "one":
                close(net, path["one"])
                continue
            name = prefix + r["arm"]
            require(name not in path)
            path[name] = net
    require(groups.keys() <= controls.keys())
    attribution(controls, rows, out)
    export(out / "ceiling.csv", [summarize(g, groups[k]) for k, g in controls.items()])


if __name__ == "__main__":
    ceiling(*map(Path, sys.argv[1:]))
