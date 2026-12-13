"""Offline review. Reconcile trade clocks, protected stops, cash, allocations and queue pairs."""

import hashlib
import json
import sys
from functools import lru_cache
from math import fsum
from pathlib import Path

from analog import NAMES
from analog_study import BOUNDS, FEES, starts
from analog_verify import cash_check
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from depth_extract import DELAYS
from entry_audit import queue
from follow_verify import clocks, dec, guard
from path_effects import compare, directions
from path_study import MODES, QUEUE, RULES, baseline, build, select
from retest_verify import attribution
from verify_minute import require, same


def recheck(p, w, mode, tick):
    d = p.side
    confirm = mode not in ("plain", "zero")
    _, arm, hit, why, cap = clocks(p, w, "confirm" if confirm else "focus")
    live = [x for x in w[15:] if x[5] > 0]
    if not confirm:
        if any(
            (not hit or x[0] < hit) and d * ((x[3] if d > 0 else x[2]) - p.stop) <= 0
            for x in live
        ):
            hit, why = 0, "broken"
    retrace = mode in ("return", "early")
    if retrace and arm:
        candidates = [x for x in live if x[0] >= arm]
        reach = [
            int(x[0])
            for x in candidates
            if d * (dec(p.entry) - dec(x[3] if d > 0 else x[2])) >= dec(tick)
        ]
        spent = [
            int(x[0]) + (0 if d * (x[1] - p.partial) >= 0 else 1)
            for x in candidates
            if d * ((x[2] if d > 0 else x[3]) - p.partial) >= 0
        ]
        if spent and (not reach or min(spent) <= min(reach)):
            hit, why = 0, "spent"
        elif reach:
            hit, why = min(reach), "trigger"
        else:
            hit, why = 0, "expired"
    fill = False
    if hit:
        op = next(x[1] for x in live if x[0] == hit)
        cap_px = dec(p.entry)
        if mode in ("plain", "confirm5"):
            raw = cap_px * (1 + d * dec(0.0005)) / dec(tick)
            cap_px = raw.to_integral_value(
                rounding="ROUND_FLOOR" if d > 0 else "ROUND_CEILING"
            ) * dec(tick)
        fill = retrace or d * (dec(op) - cap_px) <= 0
    return arm, int(hit), why, cap, fill


def verify_evidence(data, tape, root):
    frozen = json.loads((root / "evidence/events.json").read_text())
    require(
        data.events == frozen
        and len(frozen["plain"]) == 500
        and len(data.plans) == 2481
    )
    rows = loadcsv(root / "evidence/clocks.csv")
    recorded = {(r["key"], r["mode"]): r for r in rows}
    require(len(rows) == len(recorded) == len(data.plans) * len(MODES))
    for k, p in data.plans.items():
        tick = tape.meta[p.symbol]["tickSz"]
        for m in MODES:
            arm, t, why, cap, fill = recheck(p, data.windows[k], m, tick)
            r = recorded[k, m]
            z = data.states[m][k]
            if (arm, t, why, fill) != (
                int(r["arm"]),
                int(r["hit"]),
                r["reason"],
                bool(int(r["fill"])),
            ):
                raise ValueError((k, m, arm, t, why, fill, r))
            same(r["cap"], cap)
            require(
                (arm, t, why, fill) == (data.arm[k, m], z.hit, z.reason, k in frozen[m])
            )
            require(z.release == int(r["release"]) == (t + 60 if t else p.expiry))
            if fill:
                e = frozen[m][k]
                require(
                    k in frozen["plain"] and e["exit_end"] <= BOUNDS[r["sample"]][1]
                )
                qty_tick = dec(tick)
                quote = dec(p.entry)
                if m in ("plain", "confirm5"):
                    quote = (
                        quote * (1 + p.side * dec(0.0005)) / qty_tick
                    ).to_integral_value(
                        rounding="ROUND_FLOOR" if p.side > 0 else "ROUND_CEILING"
                    ) * qty_tick
                same(float(quote), e["entry"])
                require(
                    e["entry_time"] == t
                    and p.side * (e["stop"] - p.stop) >= 0
                    and e["initial_stop"] == p.stop
                    and e["half"] == p.partial
                    and e["target"] == p.target
                )
                if m == "early":
                    guard(
                        p,
                        e,
                        *tape.prices(data.series[k], p.symbol),
                        float(tick),
                        "trail",
                    )


def review(src, root):
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("path_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "f6a960df8248d70ac5b06bdcad9a6f38303577e85d7a0e35b2652cae590ef627"
    )
    out = root / "audit"
    out.mkdir()
    with StudyTape(src) as tape:
        data = build(src, tape)
        tape.prices = lru_cache(None)(tape._fetch)
        verify_evidence(data, tape, root)
        directions(data, tape, out)
        compare(data, root, out)
        accounts(
            tape,
            data,
            root,
            out,
            periods=NAMES,
            books={"late": "stock"},
            queues=QUEUE,
            rules=RULES,
            baseline=baseline,
            select=select,
            starts=starts,
        )


def accounts(
    tape, data, root, out, *, periods, books, queues, rules, baseline, select, starts
):
    """Apply the same full-account, queue and displayed-depth gates across frozen studies."""
    result = {}
    for n in periods:
        if n in books:
            folder = root / books[n]
            book = loadcsv(folder / "sensitivity.csv")
            require(len(book) == len(rules) * len(FEES) * len(DELAYS))
        d = root / n
        fees = json.loads((d / "summary.json").read_text())
        rolls = loadcsv(d / "starts.csv")
        audit = queue(root / (n + "_queue"), {}, labels=queues)
        q = json.loads((root / (n + "_queue/check.json")).read_text())
        export(
            out / (n + "_effects.csv"),
            [
                item
                for label in queues
                for item in attribution(root / (n + "_queue"), label)
            ],
        )
        for label, r in audit.items():
            require(all(q[label][k] == v for k, v in r.items()))
            require(
                q[label]["accepted"]
                == bool(r["screen"] and q[label]["conversion"]["filled"])
            )
        gates = {}
        marks = []
        for label in rules:
            x = fees[label + "_14"]
            base = fees[baseline(label) + "_14"]
            selected = [fees[label + "_" + str(bp)] for bp in FEES]
            for bp, y in zip(FEES, selected, strict=True):
                marks.extend(
                    cash_check(n, label, bp, y, d, tape, data, selector=select)
                )
            samples = [r for r in rolls if r["rule"] == label]
            wins = {}
            for bp in FEES:
                group = [r for r in samples if int(r["fee"]) == bp]
                require([r["start"] for r in group] == list(map(iso, starts(n))))
                same(group[0]["net"], fees[f"{label}_{bp}"]["net"])
                wins[bp] = sum(float(r["net"]) > 0 for r in group)
            require(
                all(
                    int(r["slots"]) <= 5
                    and float(r["max_single"]) <= 0.002500001
                    and float(r["max_total"]) <= 0.012500001
                    for r in samples
                )
            )
            tests = dict(
                positive=all(r["net"] > 0 for r in selected),
                starts=wins[14] == len(starts(n)),
                lower=x["lower"] is not None and x["lower"] > 0,
                robust=all(
                    x["markets"][m]["excluding_best"] > 0
                    for m in (("crypto", "stock") if n in books else ("crypto",))
                ),
                floors=not any(int(r["breaches"]) for r in samples),
                after_sale=not any(r["first_loss"] for r in selected),
                no_cash_return=x["back"] <= 1e-8,
                no_green_loss=x["positive_to_loss"] == 0,
            )
            if label != baseline(label):
                tests.update(
                    improved=x["net"] > base["net"],
                    paired=x["paired"]["lower"] is not None
                    and x["paired"]["lower"] > 0,
                    loss=x["debit"] >= base["debit"] - 1e-8,
                    worst=x["worst"] >= base["worst"] - 1e-8,
                    drawdown=x["dd"] <= base["dd"] + 1e-10,
                    back=x["back"] <= base["back"] + 1e-8,
                    streak=x["streak"] <= base["streak"],
                )
            if n in books:
                stress = [r for r in book if r["label"] == label]
                require(
                    {(int(r["fee"]), int(r["lag"])) for r in stress}
                    == {(bp, t) for bp in FEES for t in DELAYS}
                )
                for r in stress:
                    fills = loadcsv(
                        folder / f"{label}_{r['fee']}_{r['lag']}_trades.csv"
                    )
                    same(fsum(float(v["net"]) for v in fills), r["net"])
                    require(
                        len(fills) == int(r["n"])
                        and int(r["equity"])
                        == sum(v["market"] == "stock" for v in fills)
                    )
                tests["book"] = all(
                    float(r["net"]) > 0
                    and int(r["equity"]) > 0
                    and not int(r["breaches"])
                    and not int(r["first_loss"])
                    for r in stress
                )
            gates[label] = dict(
                total=len(starts(n)),
                wins=wins,
                tests=tests,
                passed=all(tests.values()),
            )
        export(out / (n + "_marks.csv"), marks)
        result[n] = dict(
            accounts=len(rolls),
            marks=len(marks),
            gates=gates,
            queue={k: v["accepted"] for k, v in q.items()},
        )
        print(n, len(rolls), len(marks), flush=True)
    summary = {
        label: all(result[n]["gates"][label]["passed"] for n in periods)
        for label in rules
    }
    replace = {
        label: all(result[n]["queue"][label] for n in periods) for label in queues
    }
    (out / "check.json").write_text(
        json.dumps(
            dict(samples=result, passed=summary, replace=replace),
            indent=1,
            allow_nan=False,
        )
    )
    print(summary, replace)


if __name__ == "__main__":
    review(*map(Path, sys.argv[1:]))
