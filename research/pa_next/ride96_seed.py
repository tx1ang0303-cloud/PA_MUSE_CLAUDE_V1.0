"""Freeze entry proposals and bounds only. Outcomes never enter the strategy."""

import sys
from pathlib import Path

from boost92_review import group
from compare import export
from pause95_signal import PAUSES
from pause95_stock import include, unpack
from ride96_trade import check
from verify_minute import require


def main(src, dest):
    check()
    dest.mkdir()
    plans = group(src, "signals")
    days = group(src, "days")
    windows = []
    signals = []
    for key, ds in days.items():
        pool, w, m, original = key
        if original != "bank":
            continue
        for book in ("bank", "stock"):
            if book == "stock" and pool not in {"original", "outside", "joint"}:
                continue
            seq = plans[key]
            if book == "stock":
                turn = plans[(pool, w, m, "turn")]
                require(
                    [unpack(z) for z in seq]
                    == [unpack(z) for z in turn if z["source"] not in PAUSES]
                )
                seq = [z for z in turn if include(unpack(z), "extra")]
            h = {"pool": pool, "window": w, "mode": m, "arm": book}
            windows.append(
                dict(h, lo=int(ds[0]["t"]) - 86400, hi=int(ds[-1]["t"]), n=len(seq))
            )
            signals.extend(z | h for z in seq)
    require(len(windows) == 145)
    export(dest / "windows.csv", windows)
    export(dest / "signals.csv", signals)
    print(len(windows), len(signals))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
