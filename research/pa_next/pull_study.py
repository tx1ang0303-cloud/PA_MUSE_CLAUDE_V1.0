"""Autonomous PA47 paper accounts. Same entry policies share pre-fill ceilings."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from compare import export
from opening_paths import read
from opening_study import MONTHS, Accounts
from protect_study import group
from pull_paths import STYLES, labels, load, setup
from recent_inputs import END, SHIFT
from recent_replay import interval
from signal_study import impact
from verify_minute import require, same

ORIGINAL = "trigger_runner"


def run(src, folder, sample, fee):
    dest = folder / (sample + "_" + str(fee))
    dest.mkdir()
    raw = read(folder)
    starts = [SHIFT] if sample == "recent" else MONTHS
    tabs = {
        n: []
        for n in ("accounts", "trades", "weeks", "orders", "periods", "starts", "plans")
    }
    ref = {}
    with StudyTape(src) as tape:
        for style in STYLES:
            db = load(folder, style, raw)
            seq = [
                p
                for k, p in db.plans.items()
                if (int(db.table[k]["rank"]) > 12) == (sample == "reserve")
                and p.end >= starts[0]
            ]
            book = {}
            for mode in labels(style):
                name = style + "_" + mode
                idx = {"sample": sample, "variant": name, "fee": fee}
                entries = {
                    p.key: db.events[mode][p.key]
                    for p in seq
                    if p.key in db.events[mode]
                }
                v = SimpleNamespace(
                    seq=seq, entries=entries, pending=db.pending, rank=None
                )
                # PA46's union opens the permission book for that entry method.
                same_entry = Accounts(
                    dict(idx, variant="union" if mode == "runner" else mode),
                    book,
                    starts[0],
                )
                changes = []

                def record(
                    db,
                    tape,
                    v,
                    fee,
                    start,
                    *,
                    same_entry=same_entry,
                    name=name,
                    changes=changes,
                    book=book,
                ):
                    result = same_entry(db, tape, v, fee, start)
                    values = {r["key"]: r["net"] for r in result[0]}
                    if name == ORIGINAL:
                        ref[start] = values
                    prior = ref[start]
                    changes.append(
                        {
                            "worse": impact(prior, values),
                            "new": len(values.keys() - prior.keys()),
                            "missing": len(prior.keys() - values.keys()),
                            "common": len(values.keys() & prior.keys()),
                            "worse_same": impact(book[start][2], values),
                        }
                    )
                    return result

                row, w, tx, states, *_ = group(
                    tape,
                    db,
                    v,
                    fee,
                    (starts[0], END),
                    starts,
                    "base",
                    {},
                    run_account=record,
                )
                if name == ORIGINAL:
                    base = w
                band = interval(w - base)
                same(row["stock"], same_entry.extra[0]["stock"])
                tabs["accounts"].append(
                    dict(
                        **idx,
                        **row,
                        signals=len(seq),
                        triggers=len(entries),
                        paired_lower=band["lower"],
                        paired_upper=band["upper"],
                        **changes[0],
                    )
                )
                tabs["trades"].extend(dict(**idx, **x) for x in tx)
                for x, c in zip(states, changes, strict=True):
                    x.pop("expanded")
                    tabs["starts"].append(dict(**idx, **x, **c))
                for k, arr in [
                    ("orders", same_entry.orders),
                    ("periods", same_entry.windows),
                    ("plans", same_entry.diagnostics),
                ]:
                    tabs[k].extend(dict(x, variant=name) for x in arr)
                tabs["weeks"].extend(dict(**idx, i=i, net=x) for i, x in enumerate(w))
                print(sample, fee, name, len(tx), round(row["net"], 4), flush=True)
    for k, rows in tabs.items():
        if rows:
            export(dest / (k + ".csv"), rows)


def accounts(src, dest):
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(run, src, dest, n, bp)
            for bp in (14, 7, 19)
            for n in ("recent", "primary", "reserve")
        ]
        for job in jobs:
            job.result()


def study(src, dest, expected=None):
    path = Path(__file__).with_name("pull47_protocol.json")
    require(
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "02ed3c9b17884baecdd91c657ce56cefb8d701bbaad23dc56c18222aa6329217"
    )
    setup(src, dest)
    accounts(src, dest)
    if expected is not None:
        require(inventory(dest) == inventory(expected))
        print("Identical replay")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("pull_study.py SOURCE DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:]))
