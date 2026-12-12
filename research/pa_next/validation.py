"""Post-replay sensitivity analysis only. No broker connectivity or order permissions."""

import argparse
import json
from collections import Counter
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import fmean

from safety import Intent, capacity, receipt


def sample(rows, **labels):
    result = dict(
        **labels,
        n=len(rows),
        wins=sum(r["net_r"] > 0 for r in rows),
        ambiguous=sum(r["ambiguous"] for r in rows),
    )
    for field in ("gross_r", "fee_r", "funding_r", "net_r", "stress_r"):
        result[field] = fmean(r[field] for r in rows) if rows else None
    return result


def overlaps(events, group_limit=False):
    # Event sensitivity only. Order within a bar is unknown. Lock to end of exit bar.
    active = {}
    for row in sorted(events, key=lambda item: (item["signal"], item["symbol"])):
        active = {s: v for s, v in active.items() if v[0] > row["signal"]}
        symbol = row["symbol"]
        if symbol in active:
            continue
        key = f"{symbol}/{row['signal']}"
        ticket = Intent(key, symbol, row["side"], 1, 1)
        exposure = [(s, v[1].position_risk, True) for s, v in active.items()]
        if group_limit and not capacity(
            exposure, ticket, 3, complete=True, blocked=False
        ):
            continue
        paid = receipt(ticket, key, symbol, row["side"], key, "filled", 1)
        active[symbol] = (row["exit_end"], paid)
        yield row


def screening(events, split):
    # Quarantine every trade unresolved at the calibration boundary.
    passed = set()
    table = []
    for market in ("crypto", "stock"):
        for setup in ("H1", "H2", "L1", "L2", "range_failure"):
            block = [r for r in events if (r["market"], r["setup"]) == (market, setup)]
            first = sample(
                [r for r in block if r["exit_end"] < split], market=market, setup=setup
            )
            allow = first["n"] >= 30 and first["net_r"] > 0 and first["stress_r"] > 0
            if allow:
                passed.add((market, setup))
            table.append(
                dict(
                    **first,
                    pass_research=allow,
                    later_n=sum(r["signal"] >= split for r in block),
                )
            )
    selected = [
        r
        for r in events
        if r["signal"] >= split and (r["market"], r["setup"]) in passed
    ]
    return table, list(overlaps(selected, True))


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def room_at_signal(row):
    """Cost-adjusted room based solely on the plan, before future fill and exit."""
    entry, stop, goal = (float(row[k]) for k in ("trigger", "stop", "target"))
    reward = row["side"] * (goal - entry) - 0.0007 * (entry + goal)
    loss = row["side"] * (entry - stop) + 0.0007 * (entry + stop)
    return reward / loss


def diagnose(folder, config):
    with (folder / "events.csv").open(encoding="utf-8-sig") as stream:
        events = list(DictReader(stream))
    for r in events:
        for name in ("signal", "exit_end", "ambiguous", "side"):
            r[name] = int(r[name])
        for field in ("gross_r", "fee_r", "funding_r", "net_r", "stress_r"):
            r[field] = float(r[field])
    split = (config["begin"] + config["end"]) // 2
    table, selected = screening(events, split)
    write(folder / "screen.csv", table)
    sensitivity = []
    for rule, rows in (
        ("raw", events),
        ("clear_only", [r for r in events if not r["ambiguous"]]),
        ("one_per_symbol", list(overlaps(events))),
        ("three_groups", list(overlaps(events, True))),
        ("planned_room_2x", [r for r in events if room_at_signal(r) >= 2]),
        ("screened_second", selected),
    ):
        for market in ("crypto", "stock"):
            sensitivity.append(
                sample(
                    [r for r in rows if r["market"] == market], rule=rule, market=market
                )
            )
    write(folder / "sensitivity.csv", sensitivity)
    write(
        folder / "symbols.csv",
        [
            sample([r for r in events if r["symbol"] == s], market=m, symbol=s)
            for m in ("stock", "crypto")
            for s in config[m]
        ],
    )
    print(
        "Simulated after screen:",
        len(selected),
        "Exit reasons:",
        dict(Counter(r["reason"] for r in events)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("config", type=Path)
    p = parser.parse_args()
    diagnose(p.folder, json.loads(p.config.read_text(encoding="utf8")))
