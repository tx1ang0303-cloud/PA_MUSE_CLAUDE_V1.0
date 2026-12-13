"""Compact archived PA33 / PA35 data. Only keep minutes needed by the two fixed paths."""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from allocation import quality
from analog import NAMES
from balance_study import StudyTape
from compare import export, loadcsv
from legs_inputs import rates
from payoff_study import ranking
from retest_study import reservation
from timing_inputs import merge
from verify_minute import require


def prepare(a, b, out):
    # a = prior/ in PA34, b = root of PA35
    out.mkdir()
    inputs = out / "inputs"
    inputs.mkdir()
    rows = []
    provenance = {}
    specs = {}
    values = defaultdict(list)
    expected = {}
    depth = []

    def record(path, name):
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    for source, root, original in [
        ("trend", a, ("focus", "trailF")),
        ("retest", b, ("normal", "protected")),
    ]:
        loc = root / "depth.json" if source == "trend" else root / "inputs/depth.json"
        record(loc, source + "/depth.json")
        for v in json.loads(loc.read_text()):
            x = v["row"]
            if x["rule"] not in original:
                continue
            if "signal_trigger" in x:
                del x["signal_trigger"]
            x["rule"] = ("plain", "early")[original.index(x["rule"])]
            depth.append(v)
        for j, n in enumerate(("new", *NAMES)):
            if source == "trend":
                if not j:
                    continue
                label, bank = (
                    ("earlier", "early_bank"),
                    ("bridge", "bridge_bank"),
                    ("inputs", "bank"),
                )[j - 1]
                data = a / "parent" / label
                grades = a / "parent" / bank
                src = out / (n + "View")
                merge(data, grades, a / (n + ".npz"), src, follow=True)
                folder = a / (n + "Path")
                selected = {r["key"] for r in loadcsv(folder / "decisions.csv")}
                table = [r for r in loadcsv(data / "plans.csv") if r["key"] in selected]
                require(len(table) == len(selected))
                for file in (
                    data / "plans.csv",
                    data / "minutes.npz",
                    a / (n + ".npz"),
                    grades / "grades.csv",
                    folder / "decisions.csv",
                ):
                    record(file, source + "/" + str(file.relative_to(a).as_posix()))
            else:
                src = b / "inputs"
                folder = b / "reference" / n
                table = loadcsv(folder / "watch.csv")
                record(src / "minutes.npz", source + "/minutes.npz")
                record(folder / "watch.csv", n + "/watch.csv")
            events = json.loads((folder / "events.json").read_text())
            record(folder / "events.json", source + "/" + n + "/events.json")
            with StudyTape(src) as tape:
                for r in table:
                    p = ranking(r, "floor")
                    s, k = p.symbol, p.key
                    require(k not in expected and quality(p) > 0)
                    spec = tape.meta[s]
                    require(spec == specs.setdefault(s, spec))
                    tag = source + n + r["period"]
                    a0, f = tape.prices(r["period"], s)
                    i, j0 = a0[:, 0].searchsorted([p.end - 900, p.expiry])
                    w = a0[i:j0]
                    require(
                        np.array_equal(w[:, 0], np.arange(p.end - 900, p.expiry, 60))
                    )
                    pending, _ = reservation(p, w, False)
                    hold = {s} if r.get("cohort") == "D" else set()
                    target = p.expiry
                    expected[k] = {}
                    for mode, old in zip(("plain", "early"), original, strict=True):
                        e = events[old].get(k)
                        if not e:
                            continue
                        require(
                            p.end
                            <= e["entry_time"]
                            == pending.hit
                            < e["exit_end"]
                            < p.end + 74 * 3600
                        )
                        expected[k][mode] = e
                        target = max(target, e["exit_end"])
                    require(len(expected[k]) in (0, 2))
                    left = p.end - 900
                    l, h = a0[:, 0].searchsorted([left, target])
                    require(np.array_equal(a0[l:h, 0], np.arange(left, target, 60)))
                    values[tag + "_" + s].append(a0[l:h])
                    values[tag + "_" + s + "_rates"].append(rates(f, p.end))
                    rows.append(
                        dict(
                            **asdict(p),
                            source=source,
                            sample=n,
                            series=tag,
                            edge=r["edge"],
                            family=r["family"],
                            reserved=r["reserved"],
                            hold=int(bool(hold)),
                        )
                    )
    rows.sort(key=lambda r: (r["end"], r["symbol"], r["source"]))
    arrays = {}
    for k, parts in values.items():
        block = np.unique(np.concatenate(parts), axis=0)
        require(len(block) and (np.diff(block[:, 0]) > 0).all())
        arrays[k] = block
    export(inputs / "plans.csv", rows)
    for tag, obj in [("specs", specs), ("depth", depth), ("sources", provenance)]:
        (inputs / (tag + ".json")).write_text(
            json.dumps(obj, allow_nan=False, sort_keys=True)
        )
    np.savez_compressed(inputs / "minutes.npz", **arrays)
    from analog_study import collect

    with StudyTape(inputs) as tape:
        db = collect(inputs, tape)
        for k, paths in expected.items():
            for mode in ("plain", "early"):
                require(paths.get(mode) == db.events[mode].get(k))
    print(
        "verified",
        len(rows),
        sum(map(len, expected.values())),
        len(depth),
        len(specs),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    prepare(*map(Path, sys.argv[1:]))
