"""Exploratory protection after 1R only with the wick test."""

import hashlib
from pathlib import Path

from swing87_engine import Journal, Swing, execute, policy, select
from swing87_engine import check as old
from verify_minute import require
from wave71_book import run

ARMS = ("clock", "mid", "strict")


def check():
    old()
    text = Path(__file__).with_name("swing87_extra.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(text.encode()).hexdigest()
        == "48f564d5976496e1b8a89fea12701d861f13d4e2eca3987364ffcc92875a9254"
    )


class Earlier(Swing):
    def signal(self, end, r):
        if self.tp:
            return None
        return super().signal(end, r)


def split(u):
    return dict.fromkeys(ARMS, u.parents)


def booked(plans, data, specs, rates, lo, hi, kw):
    ps = plans["clock"]
    reference = execute(ps, "clock", data, specs, rates, lo, hi, kw)
    yield "clock", reference
    for arm in ARMS[1:]:
        chosen = select(ps, "gated", reference) if arm == "strict" else ps
        rule = policy("wick", chosen, kw)
        yield (
            arm,
            run(
                chosen,
                data,
                specs,
                rates,
                rule,
                lo,
                hi,
                book_type=Journal,
                trade_type=Earlier,
            ),
        )
