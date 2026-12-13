"""Matched two-way and three-way paths, including every unranked opportunity."""

import json
import sys
from hashlib import sha256
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from clock_profit import verify_plan
from clock_study import joint
from compare import export
from context_checks import realized
from opening_paths import read
from runner_guard import ARMS, PAIRED
from step_paths import simulate
from verify_minute import require

TARGET = ("target", "gap_target")


def manifest():
    verify_plan()
    raw = (
        Path(__file__)
        .with_name("runner58_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "24f94ae3805df9b87c07991d141eadfc850e3b361c9d7483f96bb38806a7620b"
    )


def datasets(src):
    yield "main", src, joint(src, src / "extra")
    yield "fresh", src / "fresh", read(src / "fresh")


def extended(a, b):
    return bool(
        a["reason"] in TARGET and b.get("ready", 0) and b["ready"] < a["exit_end"]
    )


def unpack(table):
    bank = {a: {} for a in ARMS}
    for k, node in table.items():
        for a in ARMS:
            bank[a][k] = node.get(a, node["halves"])
    return bank


def load(folder):
    return unpack(json.loads((folder / "bank.json").read_text()))


def match(early, late):
    for f in (
        "key",
        "entry_time",
        "entry",
        "initial_stop",
        "unit",
        "first",
        "half",
        "trim",
        "trim_px",
    ):
        require(early[f] == late[f])
    if extended(early, late):
        require(
            early["first"]
            and not early["trim"]
            and early["first"] < late["ready"]
            and late["exit_end"] >= early["exit_end"]
        )
    else:
        for f in ("exit_end", "final_px", "net_r", "reason", "stop"):
            require(early[f] == late[f])


def process(root, dest):
    recorded = json.loads((root / "exits57.json").read_text())
    marks = []
    table = {}
    for panel, src, db in datasets(root):
        with StudyTape(src) as tape:
            for k in sorted(db.events["runner"]):
                require(k not in table)
                p = db.plans[k]
                row = db.table[k]
                ref = simulate(p, row, tape, "cushion_cost")
                require(ref and not ref["missing"])
                if k in recorded:
                    require(recorded.pop(k) == ref)
                node = table[k] = {"halves": ref}
                if ref["first"]:
                    for arm in ARMS[1:]:
                        x = simulate(p, row, tape, "runner_" + arm)
                        require(
                            x
                            and not x["missing"]
                            and x["first"] == ref["first"]
                            and not x["trim"]
                        )
                        node[arm] = x
                    for arm in ("confirm", "fixed", "both"):
                        a, b = PAIRED[arm]
                        match(node[a], node[b])
                if not ref["first"]:
                    continue
                for arm, (a, b) in PAIRED.items():
                    early, late = node[a], node[b]
                    tail = extended(early, late)
                    if tail:
                        require(arm not in ("lock", "halves"))
                    for fee, extra in ((14, 0), (19, 5)):
                        # A virtual four-lot position normalizes across contract sizes.
                        old = realized(ref, fee, bool(extra))
                        current = realized(early, fee, bool(extra))
                        ng = realized(late, fee, bool(extra))
                        value = (current + ng) / 2 if tail else current
                        marks.append(
                            {
                                "panel": panel,
                                "source": "fresh"
                                if panel == "fresh"
                                else (
                                    "ny"
                                    if int(row["session"]) % 86400 >= 48600
                                    else "extra"
                                ),
                                "key": k,
                                "symbol": p.symbol,
                                "market": p.market,
                                "side": p.side,
                                "rank": row["rank"],
                                "family": row["family"],
                                "arm": arm,
                                "fee": fee,
                                "extra": extra,
                                "ready": late.get("ready", 0),
                                "second": int(early["reason"] in TARGET),
                                "third": int(tail and late["reason"] in TARGET),
                                "extended": int(tail),
                                "longer": (late["exit_end"] - ref["exit_end"]) // 60,
                                "old": old,
                                "new": value,
                                "delta": value - old,
                                "worse": int(value < min(0.0, old) - 1e-8),
                            }
                        )
        print(panel, len(db.events["runner"]), len(table), flush=True)
    require(not recorded and len(table) == 2403)
    export(dest / "outcomes.csv", marks)
    (dest / "bank.json").write_text(
        json.dumps(
            table,
            default=lambda x: x.item(),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    print(len(marks), flush=True)


def run(root, dest, expected=None):
    manifest()
    dest.mkdir()
    process(root, dest)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
