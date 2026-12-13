"""Exploratory market partition, one common capital ledger."""

import hashlib
from pathlib import Path

from swing87_engine import execute
from triangle88_signal import check as old
from verify_minute import require

ARMS = ("guard", "clock", "coin", "stocks", "divide", "compact", "confirm", "add")


def check():
    old()
    data = Path(__file__).with_name("triangle88_extra.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(data.encode()).hexdigest()
        == "f9c7a2cbffc123e632f449be293bf6381cfefde6c5e5efcd2f7fad67a30c9e82"
    )


def accept(arm, p):
    require(p.m in ("crypto", "stock") and arm in ARMS)
    if arm in ("guard", "clock"):
        return p.source == "parent"
    if p.m == "crypto":
        return arm != "stocks" and p.source == "parent"
    if arm == "coin":
        return False
    if arm == "add" and p.source == "parent":
        return True
    return p.allows({"compact": "room", "confirm": "test"}.get(arm, "range"))


def split(ideas):
    check()
    out = {}
    for arm in ARMS:
        eligible = {}
        for p in ideas:
            if accept(arm, p):
                eligible.setdefault((p.s, p.drive), p)
        out[arm] = sorted(eligible.values(), key=lambda p: (p.t, -p.score, p.s))
    return out


def booked(plans, data, specs, rates, lo, hi, kw):
    for arm in ARMS:
        yield (
            arm,
            execute(
                plans[arm],
                "guard" if arm == "guard" else "clock",
                data,
                specs,
                rates,
                lo,
                hi,
                kw,
            ),
        )
