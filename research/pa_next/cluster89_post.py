"""As-of stock peer signals; a retest can never authorize a prior entry."""

import hashlib
from collections import defaultdict
from pathlib import Path

from cluster89_engine import check as check_base
from trend70_run import PERIODS
from verify_minute import require

ARMS = ("tandem", "aligned", "reverse", "aligned_pair")


def check():
    check_base()
    x = Path(__file__).with_name("cluster89_post.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(x.encode()).hexdigest()
        == "d4c2e48bce5812816fe0771a32160d36e9df955952f875355721269b9b2db4ff"
    )


def route(arm):
    require(arm in ARMS)
    return "pair" if arm == "aligned_pair" else "divide"


def classify(ideas, links):
    grouped = defaultdict(list)
    for p in ideas:
        if p.m == "stock" and p.source == "break":
            grouped[p.t].append(p)
    flags = {}
    for t, g in grouped.items():
        for p in g:
            peers = [q for q in g if q.s != p.s]
            match = []
            for q in peers:
                n, rho = links.compare(p, q)
                if n >= 48 and rho is not None and rho >= 0.70:
                    match.append(q.s)
            k = (p.s, p.side, t)
            require(k not in flags)
            flags[k] = (len(peers), tuple(sorted(match)))
    return flags


def picks(ideas, flags):
    out = {a: [] for a in ARMS}
    for p in ideas:
        if p.m == "crypto":
            if p.source == "parent":
                for z in out.values():
                    z.append(p)
            continue
        if p.source == "parent":
            continue
        k = p.s, p.side, p.origin
        if k not in flags:
            require(p.source == "retest")
            continue
        count, matched = flags[k]
        for arm in ARMS:
            direct = (
                bool(count) if arm == "tandem" else bool(matched) != (arm == "reverse")
            )
            if direct == (p.source == "break"):
                out[arm].append(p)
    for arm, selected in out.items():
        by_day = {}
        for p in selected:
            by_day.setdefault((p.s, p.drive), p)
        out[arm] = sorted(by_day.values(), key=lambda p: (p.t, -p.score, p.s))
    return out


class Context:
    def __init__(self):
        self.full = None

    def select(self, w, ideas, links, lo, hi):
        if w == "full":
            self.full = classify(ideas, links)
        flags = self.full if w in (*PERIODS, "common") else classify(ideas, links)
        require(flags is not None)
        z = picks(ideas, flags)
        require(all(lo <= p.t < hi for a in z.values() for p in a))
        return z
