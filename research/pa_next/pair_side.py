"""PA51 exploratory direction and label interventions. Only veto historical approvals."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from balance_study import StudyTape
from compare import export
from room_forecast import decisions, realized
from room_review import keyed, verify_fit
from room_transfer import fitted
from verify_minute import require, same

VETO = ("neutral", "liquid", "both")


def without_direction(rows, neutral):
    return [dict(r, side=0.0) for r in rows] if neutral else rows


def inputs_for_gate(pa48, paths):
    src = Path(__file__).with_name("pair51_side.json")
    require(
        sha256(src.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "1b3f0d2a098a0a6fd395c682547c267cc1ad1a3c5c7281c29d981ad818f219d6"
    )
    train, prior = fitted(pa48 / "result")
    exit_book = json.loads((paths / "result" / "paths51.json").read_text())[
        "pair_floor"
    ]
    with StudyTape(pa48 / "source") as tape:
        new = realized(SimpleNamespace(events={"runner": exit_book}), tape)
    require(new.keys() == prior.keys())
    for x in new.values():
        x["dead"] = 1 - x["green"]
    return train, prior, new


def forecast(panel, training, out):
    rows, _ = fitted(panel)
    train, prior, new = training
    output = []
    stats = []
    for v in ("control", *VETO):
        neutral = v in ("neutral", "both")
        x = without_direction(rows, neutral)
        history = without_direction(train, neutral)
        targets = new if v in ("liquid", "both") else prior
        fields = ("cutoff", "risk_hat", "net_hat", "positive", "quintile")
        clean = [{k: v for k, v in r.items() if k not in fields} for r in x]
        flags, meta = decisions(clean, targets, training=history)
        verify_fit(keyed(flags), meta, keyed(history), targets)
        stats.extend(dict(variant=v, **m) for m in meta)
        for f, r in zip(flags, rows, strict=True):
            same(f["stamp"], r["stamp"])
            if v == "control":
                same(f["positive"], r["positive"])
                if f["risk_hat"] is not None:
                    same(f["risk_hat"], r["risk_hat"])
                    same(f["net_hat"], r["net_hat"])
            original = int(r["positive"])
            output.append(
                {
                    "variant": v,
                    "key": f["key"],
                    "cutoff": f["cutoff"],
                    "side": int(r["side"]),
                    "rank": r["rank"],
                    "stamp": r["stamp"],
                    "market": r["market"],
                    "risk": f["risk_hat"],
                    "prediction": f["net_hat"],
                    "old": original,
                    "raw": f["positive"],
                    "admit": f["positive"] * original,
                }
            )
    export(out / "side.csv", output)
    export(out / "training.csv", stats)
