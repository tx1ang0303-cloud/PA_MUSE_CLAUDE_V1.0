"""Exploratory 1 bp allowance: rebook remaining inventory at actual cash flows."""

import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from channel82_run import record
from compare import export, loadcsv
from early83_audit import impact
from early83_run import compare
from failure85_signal import Position
from failure85_verify import verify_account
from peers86_signal import concentration
from scale81_audit import group, key
from swing87_engine import Journal, policy
from swing87_more import strings
from swing87_verify import checked_decisions
from trend70_signals import snap
from triangle88_extra import split
from triangle88_run import panels
from triangle88_signal import choose
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close
from wave71_book import run

WATCH = ("clock", "mix", "divide", "compact", "confirm")


class Buffer(Position):
    def __init__(self, *args):
        super().__init__(*args)
        self.updates = []

    def raise_stop(self, protect):
        prior = self.stop
        super().raise_stop(protect)
        require(self.d * (self.stop - prior) >= 0)
        if self.due or not self.be or self.tp or self.q <= 0:
            return
        old = self.stop
        slip = 1 - self.d * self.rule.slip / 10000
        costed = self.pnl(old * slip)
        amount = 0.0001 * self.e * self.q
        if costed >= amount:
            return
        # Marginal net change per unit of favorable stop movement.
        slope = slip * (1 - self.d * self.fee) * self.q
        candidate = snap(old + self.d * (amount - costed) / slope, self.tick, self.d)
        if self.d * (candidate - old) < self.tick * 0.999999 or not self.room(
            candidate
        ):
            return
        net = self.pnl(candidate * slip)
        close(
            net,
            self.gross
            - self.carry
            - self.paid
            + self.q
            * (self.d * (candidate * slip - self.e) - candidate * slip * self.fee),
        )
        require(amount - 1e-9 <= net <= amount + self.tick * slope + 1e-8)
        self.updates.append(
            [int(self.clock + self.rule.bar), old, candidate, net, amount, self.last]
        )
        self.stop = candidate
        self.trail += 1

    def ledger(self):
        return dict(
            **super().ledger(), updated=json.dumps(self.updates, separators=(",", ":"))
        )


def worker(task):
    parent, snapshot, pool = task
    tabs = defaultdict(list)
    for w, _, d, specs, ideas, lo, hi, modes in panels(parent, snapshot, pool):
        sets = split(ideas)
        sets["mix"] = choose(ideas, "mix")
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            for arm in WATCH:
                ps = sets[arm]
                plans = {(p.s, p.t): p for p in ps}
                b = run(
                    ps,
                    d,
                    specs,
                    rates,
                    policy("clock", ps, kw),
                    lo,
                    hi,
                    trade_type=Buffer,
                    book_type=Journal,
                )
                header = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                record(tabs, header, b, d, lo, hi)
                h = tabs["accounts"][-1]
                h.update(
                    **concentration(b.trades),
                    touched=sum(r["updated"] != "[]" for r in b.trades),
                )
                log = [strings(r) for r in b.log]
                checked_decisions(
                    [strings(r) for r in b.decisions.values()], log, plans, kw, d, hi
                )
                trades = [strings(dict(r, arm=arm)) for r in b.trades]
                verify_account(
                    strings(h), trades, log, plans, specs, d, mode, kw, hi, {}
                )
                if "minute" in mode:
                    require(not b.reasons["gap"] and not h["gaps"])
                for r in b.trades:
                    d0 = r["side"]
                    for ts, x, y, net, amount, mark in json.loads(r["updated"]):
                        require(
                            r["be"] <= ts < r["end"]
                            and (not r["tp"] or ts < r["tp"])
                            and d0 * (y - x) > 0
                            and d0 * (mark - y) > 0
                            and net + 1e-9 >= amount
                        )
    print(pool, len(tabs["accounts"]), flush=True)
    return tabs


def main(parent, snapshot, books, extra, dest):
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("triangle88_carry.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "9f6981dd49be233f4f10f7c873214268b8dbe4713257e0d36fe6f6bf7ef8a06a"
    )
    dest.mkdir()
    tabs = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        for part in pool.map(
            worker, [(parent, snapshot, k) for k in (*POOLS, "paired")]
        ):
            for k, v in part.items():
                tabs[k].extend(v)
    require(len(tabs["accounts"]) == 124 * len(WATCH))

    def prior(name):
        for source, arms in [(books, WATCH[:2]), (extra, WATCH[2:])]:
            for row in loadcsv(source / (name + ".csv")):
                if row["arm"] in arms:
                    yield row

    old = group(prior("trades"))
    baseline = {key(r): r for r in prior("accounts")}
    new = group(tabs["trades"])
    for h in tabs["accounts"]:
        i = key(h)
        a = [
            {
                **r,
                "net": float(r["net"]),
                "lots": float(r["lots"]),
                "drive": int(r["drive"]),
                "side": int(r["side"]),
                "t": int(r["t"]),
            }
            for r in old[i]
        ]
        b = new[i]
        changes = [strings(r) for r in compare(a, b)]
        calc = impact(changes, old[i], [strings(r) for r in b])
        before = baseline[i]
        close(calc["gain"], h["net"] - float(before["net"]))
        tabs["comparison"].append(
            dict(
                zip(("pool", "entry_rule", "window", "mode", "arm"), i),
                **calc,
                prior=before["net"],
                net=h["net"],
                touched=h["touched"],
                old_be=before["be_loss"],
                be_loss=h["be_loss"],
                old_tp=before["tp_loss"],
                tp_loss=h["tp_loss"],
                old_back=before["back"],
                back=h["back"],
                old_dd=before["dd"],
                dd=h["dd"],
                over=h["over"],
            )
        )
    for k, v in tabs.items():
        export(dest / (k + ".csv"), v)
    print({k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
