"""Supplementary first-touch decisions. Never remove the original protective stop."""

import hashlib
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from protect80_run import attribute, record
from protect80_trade import Plan, Protect, check
from regime79_panel import panels
from trend70_signals import snap
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_book import run

CASES = ("guard", "wait", "confirm", "green")


def verify():
    check()
    p = Path(__file__).with_name("protect80_addendum.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "3d97b5c8ce75508149493c4954eb00bb74a366235980013e1e3898696d5badb9"
    )


@dataclass(frozen=True)
class Trial(Plan):
    action: str = "guard"

    def __post_init__(self):
        super().__post_init__()
        require(
            self.action in CASES
            and self.choice == ("guard" if self.action == "guard" else "trail")
        )


class Alert(Protect):
    def __init__(self, *args):
        super().__init__(*args)
        self.line = self.stop
        self.touch = self.probe = self.sent = 0
        self.status = ""
        self.value = 0.0
        self.settle = 0.0
        self.whole = False

    def accept(self, end, kind, top, low):
        if self.touch or kind != "trail":
            return
        d = self.d
        x = snap(d * low - d * self.tick, self.tick, -d)
        if x <= 0 or d * (x - self.line) <= 0 or not self.room(x):
            return
        if self.pnl(x * (1 - d * self.rule.slip / 10000)) < 0:
            return
        self.line = x
        self.revisions.append((end, x))
        if not self.watch:
            self.watch = end
            self.state = kind
            self.test_line = d * top
            self.test_low = d * low
            self.hit_price = self.last

    def blocked(self):
        return self.be or self.trim or self.cut or self.active or self.due

    def step(self, t, r, rate, last=False):
        end = t + self.rule.bar
        real = r is not None and r[5] > 0
        if t % 900 == 0:
            self.whole = True
        self.whole = bool(self.whole and real)
        if (
            self.watch
            and not self.touch
            and real
            and not self.blocked()
            and self.d * (r[3 if self.d == 1 else 2] - self.line) <= 0
        ):
            self.touch = end
            self.status = "incomplete"
        super().step(t, r, rate, last)
        if not self.touch or self.probe or end % 900 or self.tag:
            return
        self.probe = end
        if not self.whole or self.blocked():
            self.status = "cancel"
            return
        self.value = self.mark
        self.settle = self.last
        if self.rule.action != "wait" and self.d * (self.last - self.line) > 0:
            self.status = "recovered"
        elif self.rule.action == "green" and self.mark <= 0:
            self.status = "red"
        else:
            self.status = "sent"
            self.due = self.cross = self.sent = end

    def ledger(self):
        z = super().ledger()
        require(not self.sent or self.watch < self.touch <= self.sent < self.end)
        return dict(
            z,
            line=self.line,
            touch=self.touch,
            probe=self.probe,
            sent=self.sent,
            status=self.status,
            value=self.value,
            settle=self.settle,
        )


def simulate(root, additional, fresh, dest, sample):
    verify()
    groups = (("drive", CASES),)
    cls = Alert
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, _, data, specs, lo, hi, modes in panels(root, additional, fresh, sample):
        rates = {s: dict(f) for s, (_, f) in data.items()}
        lookup = {(p.s, p.t): p for p in ps}
        for entry, arms in groups:
            plans = [p for p in ps if lo <= p.t < hi and keep(p, entry)]
            for mode, opts in modes.items():
                books = {}
                for arm in arms:
                    key = {
                        "pool": sample,
                        "entry_rule": entry,
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    rule = Trial(
                        choice="guard" if arm == "guard" else "trail",
                        action=arm,
                        **opts,
                    )
                    book = run(plans, data, specs, rates, rule, lo, hi, trade_type=cls)
                    record(key, tabs, book, data, lo, hi)
                    books[arm] = book.trades
                    if arm == "guard":
                        continue
                    against = "guard"
                    attribute(
                        tabs,
                        dict(**key, against=against),
                        books[against],
                        book.trades,
                        lookup,
                        specs,
                        data,
                        rates,
                        rule,
                        hi,
                        cls,
                    )
                    for row in (
                        tabs["paired"][-len(books[against]) :] if books[against] else []
                    ):
                        if row["watch"]:
                            require(row["state"] == "trail")
        print(sample, w, list(modes), flush=True)
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(root, additional, fresh, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, fresh, folder, s)
                for s, folder in zip(POOLS, dirs)
            ]
            for future in check_tasks:
                future.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as out:
                for j, folder in enumerate(dirs):
                    with (folder / name).open("rb") as f:
                        if j == 0:
                            header = f.readline()
                            out.write(header)
                        else:
                            require(f.readline() == header)
                        shutil.copyfileobj(f, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
