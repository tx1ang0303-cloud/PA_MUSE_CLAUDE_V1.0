"""PA50 signal-time routing. Frozen PA48/49 inputs, no broker or live config."""

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from compare import export, loadcsv
from context50 import VARIANTS, action, context_rows, forecast, outcomes
from opening_paths import read
from opening_study import POOLS, simulate
from recent_inputs import SHIFT
from room_review import keyed
from slice_study import FILTERS, inputs
from verify_minute import require

DIGEST = "d440608971490bd11cd740d1da708d95bd865c27e2d54697b5f9decf9b84740a"


def protocol():
    data = Path(__file__).with_name("context50_protocol.json").read_bytes()
    require(sha256(data.replace(b"\r\n", b"\n")).hexdigest() == DIGEST)


def build_book(bank, decisions):
    require(bank["union"].keys() == bank["slice_sync"].keys() <= decisions.keys())
    return {
        label: {
            k: bank["union" if action(decisions[k], label)[1] else "slice_sync"][k]
            for k in bank["union"]
        }
        for label in VARIANTS
    }


def fold(src, prior, out, sample, fee, origins):
    dec = keyed(loadcsv(out / "decisions.csv"))
    bank = json.loads((prior / "exits.json").read_text())
    exits = build_book(bank, dec)
    start = SHIFT if sample == "recent" else origins[0]
    for rule in FILTERS:

        def choose(db, pool, label, rule=rule):
            require(dec.keys() == db.plans.keys())
            return [
                p
                for k, p in db.plans.items()
                if p.end >= start
                and (int(db.table[k]["rank"]) > 12) == (pool == "reserve")
                and (rule == "union" or int(dec[k]["positive"]))
                and action(dec[k], label)[0]
            ]

        simulate(
            src,
            out / rule,
            sample,
            fee,
            variants=VARIANTS,
            choose=choose,
            origins=origins,
            exit_book=exits,
        )


def study(pa48, pa49, dest, expected=None):
    protocol()
    dest.mkdir()

    def features(src, prior):
        return context_rows(src, read(prior), keyed(loadcsv(prior / "evidence.csv")))

    original = features(pa48 / "source", pa48 / "result")
    labels = outcomes(json.loads((pa49 / "result" / "exits.json").read_text()))
    with (
        TemporaryDirectory(dir=dest) as folder,
        ProcessPoolExecutor(max_workers=6) as pool,
    ):
        futures = []
        for panel, src, prior, out, origins in inputs(pa48, dest, Path(folder)):
            out.mkdir()
            for name in FILTERS:
                (out / name).mkdir()
                for file in ("paths.json", "signals.csv", "rank.csv"):
                    shutil.copyfile(prior / file, out / name / file)
            scores, meta = forecast(features(src, prior), original, labels)
            export(out / "decisions.csv", scores)
            export(out / "training.csv", meta)
            futures.extend(
                pool.submit(fold, src, pa49 / panel, out, n, bp, origins)
                for bp in (14, 7, 19)
                for n in reversed(POOLS)
            )
        for job in futures:
            job.result()
    if expected is not None:
        require(inventory(dest) == inventory(expected))
        print("Identical PA50 replay")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("context_study.py PA48 PA49 NEW_DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:]))
