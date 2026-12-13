"""Combined market ranks and a single paper ledger. Never sum parallel test accounts."""

import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import prepare, read
from opening_review import review
from opening_study import POOLS
from room_features import STYLES, extract
from room_forecast import decisions, realized
from room_review import keyed, verify_fit
from room_stats import report
from room_study import simulate_fold
from room_transfer import ORIGINS, fitted
from verify_minute import require


def union(left, right):
    if not left.keys().isdisjoint(right.keys()):
        raise ValueError("duplicated instrument or record")
    return left | right


def combine(left, right, src):
    meta = union(*(json.loads((d / "specs.json").read_text()) for d in (left, right)))
    require(len(meta) == 191)
    (src / "specs.json").write_text(json.dumps(meta, sort_keys=True))
    for name in ("sessions.npz", "minutes.npz"):
        seen = set()
        with ZipFile(src / name, "x") as z:
            for d in (left, right):
                with ZipFile(d / name) as old:
                    for k in old.namelist():
                        require(
                            k.endswith(".npy") and k not in seen and Path(k).name == k
                        )
                        z.writestr(k, old.read(k))
                        seen.add(k)
    return meta


def rerank(left, right):
    bank = defaultdict(dict)
    for r in left + right:
        pool = bank[r["session"], r["market"]]
        require(r["symbol"] not in pool)
        pool[r["symbol"]] = r
    for session, market in sorted(bank):
        pool = bank[session, market]
        ordered = sorted(pool, key=lambda s: (-float(pool[s]["prior"]), s))
        for n, s in enumerate(ordered[:24], 1):
            yield dict(pool[s], rank=str(n))


def paired_data(core, outside, dest):
    rows = [loadcsv(x / "rank.csv") for x in (core, outside)]
    ref = list(rerank(*rows))
    require(loadcsv(dest / "rank.csv") == ref)
    prior = union(*(keyed(loadcsv(root / "evidence.csv")) for root in (core, outside)))
    previous = union(
        *(keyed(loadcsv(root / "resolved.csv")) for root in (core, outside))
    )
    actual = keyed(loadcsv(dest / "evidence.csv"))
    outcomes = keyed(loadcsv(dest / "resolved.csv"))
    require(
        actual.keys() <= prior.keys()
        and outcomes.keys() == (previous.keys() & actual.keys())
    )
    for k, r in actual.items():
        old = prior[k]
        require(int(r["rank"]) >= int(old["rank"]) and r == dict(old, rank=r["rank"]))
    for k, r in outcomes.items():
        require(r == previous[k])
    return actual, outcomes


def mixed(left, right, core, outside, dest, audit, expected=None, expected_audit=None):
    policy = Path(__file__).with_name("room48_mixed.json")
    require(
        hashlib.sha256(policy.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "b14ee23836456522e9fd359b6c78781898ff430c563bcfec8b83a217172a39a9"
    )
    with TemporaryDirectory(dir=dest.parent) as temp:
        src = Path(temp)
        combine(left, right, src)
        dest.mkdir()
        prepare(src, dest)
        db = read(dest)
        training, old = fitted(core)
        with StudyTape(src) as tape:
            xs = extract(src, tape, db)
            scores, meta = decisions(xs, old, training=training)
            ys = realized(db, tape)
        export(dest / "evidence.csv", scores)
        export(dest / "snapshots.csv", meta)
        export(dest / "resolved.csv", list(ys.values()))
        rows, outcomes = paired_data(core, outside, dest)
        meta = loadcsv(dest / "snapshots.csv")
        chronology = verify_fit(
            rows,
            meta,
            keyed(loadcsv(core / "evidence.csv")),
            keyed(loadcsv(core / "resolved.csv")),
        )
        print("Rank, plan, prediction and outcome checks passed", flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs = [
                pool.submit(simulate_fold, src, dest, p, b, ORIGINS)
                for b in (14, 7, 19)
                for p in reversed(POOLS)
            ]
            for task in jobs:
                task.result()

        def admit(p, record, label):
            return p.end >= ORIGINS[0] and (
                label == "union" or int(rows[p.key][label.removesuffix("_free")]) == 1
            )

        review(
            src, dest, audit, variants=STYLES, admit=admit, strict=True, origins=ORIGINS
        )
        export(audit / "chronology.csv", chronology)
        report(dest, audit, rows, outcomes, meta, ORIGINS)
        if expected is not None:
            require(
                inventory(dest) == inventory(expected)
                and inventory(audit) == inventory(expected_audit)
            )
            print("Combined account matched")


if __name__ == "__main__":
    if len(sys.argv) not in (7, 9):
        raise SystemExit(
            "room_mixed.py ORIGINAL_DATA ADDITIONAL_DATA ORIGINAL_RESULT ADDITIONAL_RESULT DEST AUDIT [EXPECTED EXPECTED_AUDIT]"
        )
    mixed(*map(Path, sys.argv[1:]))
