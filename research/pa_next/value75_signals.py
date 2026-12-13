"""Price-action screens frozen at the instant of the original order."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from floor72_run import subset
from follow73_data import attach
from prepare import aggregate
from swing74_entry import Setup
from trend70_signals import snap
from verify_minute import require
from wave71_rank import FOUR

ARMS = ("ref", "space", "firm", "wave", "both")
N = 121 * 16


def check():
    p = Path(__file__).with_name("value75_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "988cdaa8f0669cf07a200c444a4f61f2eef8956c146e160b8787ab1c6547c890"
    )


@dataclass(frozen=True)
class Screen(Setup):
    unit_target: float
    net_room: float
    planned_loss: float
    pushes: int
    space: bool
    firm: bool
    wave: bool
    both: bool

    def keep(self, arm):
        require(arm in ARMS)
        return arm == "ref" or bool(getattr(self, arm))


def highs(h):
    c = h[2:-2]
    return 2 + np.flatnonzero(
        (c > h[:-4]) & (c > h[1:-3]) & (c > h[3:-1]) & (c > h[4:])
    )


def legs(h, l):
    k = len(l) - 1 - int(np.argmin(l[::-1]))
    return sum(1 for i in highs(h) if i > k and h[i] > max(h[k:i]))


def reward(entry, stop, target, d):
    cost = 0.0019
    e = entry * (1 + d * 0.0005)
    s = stop * (1 - d * 0.0005)
    return d * (target - e) - cost * (target + e), d * (e - s) + cost * (e + s)


def grade(p, history, tick):
    require(
        len(history) == N
        and history[-1, 0] == p.t - 900
        and history[0, 0] == p.t - 121 * FOUR
        and np.all(np.diff(history[:, 0]) == 900)
    )
    d = p.side
    x = aggregate(history.reshape(-1, 16, 6))
    h = d * x[:, 2 if d == 1 else 3]
    l = d * x[:, 3 if d == 1 else 2]
    left = len(x) - 19
    top = max(h[left:-1])
    bottom = min(l[left:-1])
    require(top == d * p.level and top < d * x[-1, 4] and p.R > 0)
    e = d * p.entry
    cap = min(2 * top - bottom, e + 2 * p.R)
    for i in highs(h):
        if i < left and h[i] > e and h[i] > max(h[i + 1 :]):
            cap = min(cap, h[i])
    target = max(tick, snap(cap * d, tick, -d))
    net, loss = reward(p.entry, p.stop, target, d)
    require(loss > 0)
    strong = bool(
        min(history[-2:, 5]) > 0
        and min(d * history[-2:, 4]) > top
        and d * history[-1, 4] - top >= 0.0043 * p.entry
    )
    pushes = legs(h[left:], l[left:-1])
    room = bool(net >= loss)
    return Screen(
        **asdict(p),
        origin=p.t,
        first_entry=p.entry,
        first_stop=p.stop,
        anchor=0,
        unit_target=target,
        net_room=net,
        planned_loss=loss,
        pushes=pushes,
        space=room,
        firm=strong,
        wave=pushes < 2,
        both=room and strong,
    )


def build(data, specs, ranks, *limits):
    check()
    raw = attach(subset(data, specs, ranks, *limits), data)
    result = []
    for p in raw:
        a = data[p.s][0]
        j = a[:, 0].searchsorted(p.t)
        result.append(grade(p, a[j - N : j], float(specs[p.s]["tickSz"])))
    return result
