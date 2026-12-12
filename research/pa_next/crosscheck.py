"""Match reconstructed OHLC and funding to a separate 15-minute export on common timestamps."""

import argparse
from pathlib import Path

import numpy as np

from compare import export
from prepare import universe


def check(cache, old):
    results = []
    for s in universe():
        with (
            np.load(cache / (s + ".npz")) as data,
            np.load(old / (s + ".npz")) as historic,
        ):
            row = {"symbol": s}
            for kind, ix in [("bars", 5), ("funding", 2)]:
                a, b = data[kind], historic[kind]
                stamps, i, j = np.intersect1d(
                    a[:, 0] * 1000, b[:, 0], return_indices=True
                )
                x, y = a[i, 1:ix], b[j, 1:ix]
                row[kind] = len(stamps)
                row[kind + "_different"] = int(
                    np.any(~np.isclose(x, y, rtol=1e-10, atol=1e-16), axis=1).sum()
                )
                row[kind + "_max_abs"] = float(np.max(abs(x - y)))
            results.append(row)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("cache", "historical", "out"):
        p.add_argument(name, type=Path)
    x = p.parse_args()
    rows = check(x.cache, x.historical)
    export(x.out, rows)
    for k in ["bars", "funding"]:
        print(k, sum(r[k] for r in rows), sum(r[k + "_different"] for r in rows))
