"""Normalize the same PA41 books to two independent fresh starts. Never load a private account."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from recent_extend import unique
from recent_inputs import END, JOIN, LEFT, date, rd
from verify_minute import require


def combine(p, tail, dest):
    dest.mkdir()
    meta = {}
    signals = []
    origins = {}
    frames = defaultdict(list)
    minutes = defaultdict(list)
    rates = defaultdict(list)
    # The short lead-in permits a setup that was observable before the opening reset.
    for g in ["inputs", "extra", "broad", "tail"]:
        folder = tail if g == "tail" else p / g
        records = [
            r for r in loadcsv(folder / "signals.csv") if int(r["end"]) >= LEFT - 7200
        ]
        symbols = {(r["symbol"], r["period"]) for r in records}
        specs = rd(folder / "specs.json")
        with np.load(folder / "frames.npz") as f, np.load(folder / "minutes.npz") as m:
            for s, n in sorted(symbols):
                k = n + "_" + s
                if s in meta:
                    require(
                        all(
                            specs[s][key] == meta[s][key]
                            for key in ("ctVal", "minSz", "lotSz", "tickSz")
                        )
                    )
                meta[s] = specs[s]
                x = f[k]
                x = x[x[:, 0] >= date("08-15")]
                if frames[s]:
                    x = x[x[:, 0] > JOIN]
                if len(x):
                    frames[s].append(x)
                a = m[k]
                a = a[(a[:, 0] >= LEFT - 10800) & (a[:, 0] < END)]
                b = m[k + "_rates"]
                b = b[(b[:, 0] >= LEFT - 86400) & (b[:, 0] < END)]
                if len(a):
                    minutes[s].append(a)
                if len(b):
                    rates[s].append(b)
        for r in records:
            require(int(r["coverage"]) and r["key"] not in origins)
            origins[r["key"]] = g
            signals.append(dict(r, period="late"))
    signals.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    export(dest / "signals.csv", signals)
    (dest / "origins.json").write_text(json.dumps(origins, sort_keys=True))
    (dest / "specs.json").write_text(json.dumps(meta, sort_keys=True))
    np.savez_compressed(
        dest / "frames.npz", **{"late_" + s: unique(v) for s, v in frames.items()}
    )
    out = {}
    for s in sorted(meta):
        k = "late_" + s
        out[k] = unique(minutes[s])
        out[k + "_rates"] = unique(rates[s]) if rates[s] else np.empty((0, 2))
    np.savez_compressed(dest / "minutes.npz", **out)
    print("signals", len(signals), "symbols", len(meta), flush=True)


if __name__ == "__main__":
    combine(*map(Path, sys.argv[1:]))
