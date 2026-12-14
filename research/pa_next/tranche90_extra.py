"""Post hoc experiment. Only the next executable bar can act on a new floor."""

import hashlib
import json
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from cluster89_post import Context
from compare import export
from swing87_engine import Journal, policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_run import select, totals
from tranche90_trade import Legs, Levels
from tranche90_trade import check as parent_check
from trend70_signals import snap
from triangle88_run import panels
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import orders
from wave71_book import run

ARMS = ("near_safe", "near_bank", "early_safe", "one_safe", "brake_bank")


def check():
    parent_check()
    path = Path(__file__).with_name("tranche90_extra.txt")
    require(
        hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
        == "d783e3204c3a180d9cec5acdbefb7625108d61550d34425b49dcfccc56bdef48"
    )


class Protected(Legs):
    def __init__(self, *args, kind, **kwargs):
        require(kind in ARMS)
        source, self.goal = kind.split("_")
        super().__init__(*args, arm=source, **kwargs)
        self.history = []

    def step(self, t, r, rate, last=False):
        super().step(t, r, rate, last)
        h = self.h
        if (
            self.tag
            or not self.part
            or self.half_net <= 1e-8
            or h.due
            or r is None
            or r[5] <= 0
        ):
            return
        end = t + h.rule.bar
        q = self.u * self.fraction
        require(self.fraction == 0.5 and q > 0 and t + h.rule.bar >= self.part)
        need = (self.half_net if self.goal == "bank" else 0) + 0.0001 * h.e * q
        old = h.stop
        net = self.net(old * self.slip)
        if net >= need - 1e-10:
            return
        slope = q * self.slip * (1 - self.d * self.fee)
        x = snap(old + self.d * (need - net) / slope, self.tick, self.d)
        require(self.d * (x - old) > 0 and self.net(x * self.slip) >= need - 1e-8)
        if x <= 0 or not h.room(x):
            h.due = end
        else:
            h.stop = x
            h.trail += 1
        self.history.append(
            (int(end), old, x, need, net, float(h.last), int(bool(h.due)))
        )

    def ledger(self):
        old = super().ledger()
        for k in list(old):
            if k.startswith("ref_") or k in ("gain", "change"):
                del old[k]
        return dict(**old, updates=json.dumps(self.history, separators=(",", ":")))


def worker(args):
    parent, snapshot, pool, dest = args
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    ctx = Context()
    for w, raw, d, specs, ideas, lo, hi, modes in panels(parent, snapshot, pool):
        levels = Levels(raw)
        ps = select(ctx, w, ideas, lo, hi)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for m, opt in modes.items():
            for s in ("divide", "tandem"):
                plans = ps[s]
                for arm in ARMS:
                    maker = partial(Protected, kind=arm, levels=levels, specs=specs)
                    b = run(
                        plans,
                        d,
                        specs,
                        rates,
                        policy("clock", plans, opt),
                        lo,
                        hi,
                        trade_type=maker,
                        book_type=Journal,
                    )
                    log = [strings(z) for z in b.log]
                    checked_decisions(
                        [strings(z) for z in b.decisions.values()],
                        log,
                        {(p.s, p.t): p for p in plans},
                        opt,
                        d,
                        hi,
                    )
                    orders(log, len(b.trades))
                    head = {
                        "pool": pool,
                        "window": w,
                        "mode": m,
                        "signal": s,
                        "arm": arm,
                    }
                    for z in b.trades:
                        z["change"] = z["gain"] = 0.0
                    row, mo = totals(b)
                    for z in b.trades:
                        del z["change"], z["gain"]
                    del row["retained"], row["gained"]
                    row["updated"] = sum(z["updates"] != "[]" for z in b.trades)
                    if "minute" in m:
                        require(not b.reasons["gap"] and not row["gaps"])
                    tabs["accounts"].append(dict(**head, **row))
                    tabs["trades"].extend(dict(**head, **z) for z in b.trades)
                    tabs["months"].extend(
                        dict(**head, month=k, net=v) for k, v in mo.items()
                    )
                    tabs["orders"].extend(
                        {
                            **head,
                            "base": "",
                            "nominal": "",
                            "risk": "",
                            "reserve": "",
                            **v,
                        }
                        for v in b.log
                    )
                    if w in ("recent", "full"):
                        tabs["days"].extend(dict(**head, **v) for v in b.days)
        print(pool, w, flush=True)
    for k, v in tabs.items():
        export(dest / (k + ".csv"), v)


def main(parent, snapshot, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        args = [(parent, snapshot, p, Path(tmp) / p) for p in (*POOLS, "paired")]
        with ProcessPoolExecutor(4) as jobs:
            list(jobs.map(worker, args))
        for path in sorted(args[0][-1].glob("*.csv")):
            with (dest / path.name).open("xb") as f:
                for i, (_, _, pool, d) in enumerate(args):
                    if pool == "paired" and path.name == "days.csv":
                        continue
                    with (d / path.name).open("rb") as stream:
                        if not i:
                            header = stream.readline()
                            f.write(header)
                        else:
                            require(stream.readline() == header)
                        shutil.copyfileobj(stream, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
