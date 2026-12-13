"""PA51 offline path generator. Freeze the entry signals and replay each stop clock."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from context_checks import realized
from legs_inputs import rates
from opening_paths import read
from pair_guard import PAIRS
from recent_inputs import END
from regime_study import replay
from slice_guard import Reference
from slice_study import inputs
from verify_minute import require, same

ARMS = ("union", "sync", *PAIRS)
FEES = (14, 7, 19)


def manifest():
    b = Path(__file__).with_name("pair51_booked.json")
    require(
        sha256(b.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "4a16980c9faedd3f55be3588b76a2328a1c45fb4bc8c63ee52bf0568991885a0"
    )
    p = Path(__file__).with_name("pair51_protocol.json")
    require(
        sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "9c607ccad886a751de4fa39868c4314115da7dacef40f230719123bb7ab1dba4"
    )


def build(src, panel, out):
    db = read(panel)
    flags = {r["key"]: int(r["positive"]) for r in loadcsv(panel / "evidence.csv")}
    require(db.plans.keys() == flags.keys())
    book = {label: {} for label in ARMS}
    with StudyTape(src) as tape:
        for k, ref in db.events["runner"].items():
            p = db.plans[k]
            a, f = tape.prices("range", p.symbol)
            timeline = Reference(k)
            for v in ARMS:
                e = replay(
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
                    trial={"union": "runner", "sync": "slice_sync"}.get(v, v),
                    trace=timeline,
                )
                if v == "union":
                    require(ref == e)
                require(
                    e and not e["missing"] and e["exit_end"] <= ref["exit_end"] <= END
                )
                require(
                    p.side * (e["stop"] - p.stop) >= 0
                    and not (e["first"] and e["trim"])
                )
                for name in (
                    "entry",
                    "entry_time",
                    "unit",
                    "initial_stop",
                    "target",
                    "half",
                ):
                    same(ref[name], e[name])
                book[v][k] = e
    (out / "paths51.json").write_text(
        json.dumps(book, default=lambda x: x.item(), sort_keys=True, allow_nan=False)
    )
    rows = []
    for v in ARMS:
        for bp in FEES:
            for positive in (0, 1):
                group = [k for k in book[v] if not positive or flags[k]]
                paths = [book[v][k] for k in group]
                n = [realized(e, bp, False) for e in paths]
                lost = {}
                for old in ("union", "sync"):
                    lost[old + "_worse"] = sum(
                        net < min(0, realized(book[old][k], bp, False)) - 1e-8
                        for k, net in zip(group, n, strict=True)
                    )
                rows.append(
                    dict(
                        variant=v,
                        fee=bp,
                        filtered=positive,
                        n=len(n),
                        mean_r=sum(n) / len(n),
                        sold=sum(bool(e.get("slice_time")) for e in paths),
                        skipped=sum(e.get("discarded", 0) for e in paths),
                        **lost,
                    )
                )
    export(out / "paths.csv", rows)
    print(panel.name, len(book["sync"]), flush=True)


def run(root, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as temp, ProcessPoolExecutor(max_workers=3) as w:
        tasks = []
        for panel, src, prior, out, _ in inputs(root, dest, Path(temp)):
            out.mkdir()
            tasks.append(w.submit(build, src, prior, out))
        for task in tasks:
            task.result()
    if expected:
        require(inventory(dest) == inventory(expected))
        print("Equivalent paths")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("pair_paths.py PA48 DEST [EXPECTED]")
    run(*map(Path, sys.argv[1:]))
