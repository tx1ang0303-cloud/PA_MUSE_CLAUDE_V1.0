"""Reconstruct the first close inside the range directly from raw execution bars."""

import csv
import sys
from pathlib import Path

from floor72_audit import align
from verify_minute import require
from wave71_audit import close


def control(study, root):
    def rows(path, entry):
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["arm"] == "guard" and r["entry_rule"] == entry:
                    r["entry_rule"] = "drive"
                    yield r

    for name in ("accounts.csv", "trades.csv"):
        for old, new in zip(
            rows(root / "accounts" / name, "drive"),
            rows(study / name, "line"),
            strict=True,
        ):
            align([old], [new])


def verify(z, data, mode):
    d, start, end, part, once, twice, defend, executed = map(
        int,
        (
            z[k]
            for k in (
                "side",
                "start",
                "end",
                "part",
                "once",
                "twice",
                "defend",
                "executed",
            )
        ),
    )
    level, fill, stop = map(float, (z[k] for k in ("level", "fill", "stop")))
    width = 60 if "minute" in mode else 900
    a = data[0]
    tape = a[a[:, 0].searchsorted(start) : a[:, 0].searchsorted(end)]
    horizon = min(
        [end]
        + [int(z[k]) for k in ("be", "active", "due", "part", "request") if int(z[k])]
    )
    first = second = previous = 0
    for j, b in enumerate(tape):
        dt = int(b[0]) + width
        if dt >= horizon:
            break
        if dt % 900 or dt - 900 <= start or b[5] <= 0:
            continue
        if dt % 14400 == 0 and d * (b[4] - fill) <= -abs(fill - stop) / 2:
            break
        left = j + 1 - 900 // width
        if left < 0 or tape[left, 0] != dt - 900 or d * (b[4] - level) >= 0:
            continue
        if not first:
            first = dt
        if dt - previous == 900 and not second:
            second = dt
        previous = dt
    require(first == once and second == twice)
    should = 0 if z["arm"] == "guard" else first if z["arm"] == "single" else second
    require(should == defend)
    if not defend:
        require(not executed and z["trim"] != "inside")
        return
    require(not int(z["request"]))
    later = tape[(tape[:, 0] >= defend) & (tape[:, 5] > 0)]
    if not len(later):
        require(not executed and z["tag"] == "mark")
    elif d * (later[0, 1] - stop) <= 0:
        require(not executed and z["tag"] == "gap_stop")
    else:
        require(part == executed == int(later[0, 0]) + width and z["trim"] == "inside")
        close(
            float(z["partial"]),
            later[0, 1] * (1 - d * (0.0005 if "stress" in mode else 0)),
        )


if __name__ == "__main__":
    from retest77_audit import main

    main(*map(Path, sys.argv[1:]))
