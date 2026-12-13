"""PA49. Preserve the PA48 entry book. Only an offline system position may be split."""

import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import loadcsv
from legs_inputs import rates
from opening_paths import read
from opening_study import MONTHS, POOLS, simulate
from recent_inputs import END, SHIFT
from regime_study import replay
from room_mixed import combine
from room_transfer import ORIGINS
from slice_guard import RULES, SYNC, Reference
from verify_minute import require, same

PROTOCOL = "ccc2cd730d569d0269fd40fcb3b1e85ed97b26833d1bb15f6b8bd1450e1179b2"
LABELS = ("union", *RULES, "mid_immediate")
PANELS = ("combined", "outside", "result")
FILTERS = ("positive_free", "union")


def check_protocol():
    p = Path(__file__).with_name("slice49_protocol.json")
    require(
        hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PROTOCOL
    )
    sync = p.with_name("slice49_sync.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(sync).hexdigest()
        == "65da5bdda7250378011bc7aedd0836d92cbdd6e9804b9f9b7640691477635b38"
    )


def paths(src, panel, out):
    db = read(panel)
    book = {rule: {} for rule in LABELS}
    with StudyTape(src) as tape:
        for k, old in db.events["runner"].items():
            p = db.plans[k]
            a, f = tape.prices("range", p.symbol)
            guards = Reference(k)
            for rule in LABELS:
                event = replay(
                    p,
                    db.table[k],
                    tape.meta,
                    set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    overlay="staged",
                    not_before=p.end,
                    wait_minutes=15,
                    take_bounce=True,
                    trial="runner" if rule == "union" else rule,
                    trace=guards if rule == "union" or rule in SYNC else None,
                )
                require(event and not event["missing"] and event["exit_end"] <= END)
                require(p.side * (event["stop"] - p.stop) >= 0)
                require(not (event["first"] and event["trim"]))
                if rule == "union":
                    require(event == old)
                for field in (
                    "entry",
                    "entry_time",
                    "initial_stop",
                    "unit",
                    "target",
                    "half",
                ):
                    same(old[field], event[field])
                if rule in SYNC:
                    require(event["exit_end"] <= old["exit_end"])
                if event.get("slice_time"):
                    require(
                        event["entry_time"]
                        < event["slice_arm"]
                        <= event["slice_time"]
                        == event["trim"]
                        < event["exit_end"]
                        and event["slice_px"] == event["trim_px"]
                    )
                book[rule][k] = event
    (out / "exits.json").write_text(
        json.dumps(book, default=lambda x: x.item(), sort_keys=True, allow_nan=False)
    )
    print(panel.name, len(book["union"]), "paths per rule", flush=True)


def fold(src, out, pool, fee, origins):
    exits = json.loads((out / "exits.json").read_text())
    flags = {r["key"]: int(r["positive"]) for r in loadcsv(out / "evidence.csv")}
    for rule in FILTERS:

        def select(db, sample, label, rule=rule):
            require(flags.keys() == db.plans.keys())
            t = SHIFT if sample == "recent" else origins[0]
            return [
                p
                for k, p in db.plans.items()
                if p.end >= t
                and (int(db.table[k]["rank"]) > 12) == (sample == "reserve")
                and (rule == "union" or flags[k])
            ]

        simulate(
            src,
            out / rule,
            pool,
            fee,
            variants=LABELS,
            choose=select,
            origins=origins,
            exit_book=exits,
        )


def inputs(root, dest, combined):
    combine(root / "source", root / "transfer", combined)
    layout = (combined, root / "transfer", root / "source")
    for panel, src in zip(PANELS, layout, strict=True):
        yield (
            panel,
            src,
            root / panel,
            dest / panel,
            MONTHS if panel == "result" else ORIGINS,
        )


def study(root, dest, expected=None):
    check_protocol()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ProcessPoolExecutor(max_workers=5) as pool,
    ):
        layout = list(inputs(root, dest, Path(temp)))
        jobs = []
        for panel, src, prior, out, origins in layout:
            out.mkdir()
            shutil.copyfile(prior / "evidence.csv", out / "evidence.csv")
            for rule in FILTERS:
                (out / rule).mkdir()
                for name in ("paths.json", "rank.csv", "signals.csv"):
                    shutil.copyfile(prior / name, out / rule / name)
            jobs.append(pool.submit(paths, src, prior, out))
        batches = []
        for job, (_, src, _, out, origins) in zip(jobs, layout, strict=True):
            job.result()
            batches.extend(
                pool.submit(fold, src, out, sample, fee, origins)
                for fee in (14, 7, 19)
                for sample in reversed(POOLS)
            )
        for job in batches:
            job.result()
    if expected is not None:
        require(inventory(dest) == inventory(expected))
        print("Identical PA49 replay")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("slice_study.py PA48 NEW_DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:]))
