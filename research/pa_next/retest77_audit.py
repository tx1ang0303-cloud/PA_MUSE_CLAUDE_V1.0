"""Independent reconstruction of execution opportunities, cash, order state and attribution."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import test_phase
from retain76_audit import attribution
from retest77_trade import ARMS, check
from trend70_data import RECENT, START, date
from value75_more import keep
from value75_panel import POOLS
from value75_run import batches
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY


def key(r):
    return tuple(r[k] for k in ("pool", "entry_rule", "window", "mode", "arm"))


def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def match(root, study, roll):
    import csv

    def select(path):
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["arm"] in ("guard", "half"):
                    yield r

    for folder, old, file in (
        (study, "accounts", "accounts"),
        (study, "accounts", "trades"),
        (roll, "rolling", "rolling"),
    ):
        # Stream the comparison. Preserve every earlier column and ordering.
        for r, s in zip(
            select(root / old / (file + ".csv")),
            select(folder / (file + ".csv")),
            strict=True,
        ):
            align([r], [s])


def bootstrap(roll, months, variants=ARMS, entry="drive"):
    rng = np.random.default_rng(77)
    ii = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    expect = [date(s) for s in range(START, RECENT + 1, DAY)]
    for sample in POOLS:
        for mode in ("base", "stress"):
            for arm in variants:
                z = [
                    r
                    for r in roll
                    if (r["pool"], r["mode"], r["arm"]) == (sample, mode, arm)
                ]
                require(
                    [r["start"] for r in z] == expect
                    and len(z) == 589
                    and max(int(r["slots"]) for r in z) <= 5
                )
                require(all(int(r["extended"]) == int(r["eligible"]) for r in z))
                x = np.array([float(r["pct"]) for r in z])
                series = months[sample, entry, "full", mode, arm]
                require(
                    len(series) == 23
                    and series[0]["month"] == "2025-02"
                    and series[-1]["month"] == "2026-12"
                )
                m = np.array([float(r["net"]) for r in series[:-1]])
                money = m[ii].sum(axis=1)
                if arm == "guard":
                    base = money
                low, high = np.percentile(money, [2.5, 97.5])
                dl, dh = np.percentile(money - base, [2.5, 97.5])
                yield {
                    "pool": sample,
                    "mode": mode,
                    "arm": arm,
                    "positive": int(sum(x > 0)),
                    "median": np.median(x),
                    "minimum": min(x),
                    "start": z[x.argmin()]["start"],
                    "last": z[x.argmin()]["last"],
                    "max_dd": max(float(r["dd"]) for r in z),
                    "over": max(int(r["over"]) for r in z),
                    "months": int(sum(m > 0)),
                    "med_month": np.median(m),
                    "low_month": min(m),
                    "top_month": max(m),
                    "total": sum(m),
                    "low": low,
                    "high": high,
                    "delta_low": dl,
                    "delta_high": dh,
                }


def observe(z, data, mode):
    a, f = data
    width = 60 if "minute" in mode else 900
    d, start, end, part, request, bank, cross = [
        int(z[k]) for k in ("side", "start", "end", "part", "request", "bank", "cross")
    ]
    u, e, partial, price_risk = [
        float(z[k]) for k in ("u", "fill", "partial", "price_risk")
    ]
    close(price_risk, u * abs(e - float(z["stop"])))
    fee, slip = (0.0019, 0.0005) if "stress" in mode else (0.0014, 0)
    tape = a[a[:, 0].searchsorted(start) : a[:, 0].searchsorted(end)]
    carry = []
    for stamp, rate in f[
        f[:, 0].searchsorted(start, "right") : f[:, 0].searchsorted(end)
    ]:
        j = tape[:, 0].searchsorted(stamp) - 1
        while j >= 0 and tape[j, 5] <= 0:
            j -= 1
        require(j >= 0)
        carry.append(
            (stamp, u * d * rate * tape[j, 4] * (0.5 if part and part <= stamp else 1))
        )

    def val(x, t, opening=False):
        average = (partial + x) / 2 if part and part <= t else x
        paid = sum(c for stamp, c in carry if stamp < t or (opening and stamp == t))
        return u * (d * (average - e) - fee * (average + e)) - paid

    def following(j):
        while j < len(tape) and tape[j, 5] <= 0:
            j += 1
        if j < len(tape):
            return int(tape[j, 0]), tape[j, 1] * (1 - d * slip)
        return 0, 0.0

    if cross:
        t, price = following(tape[:, 0].searchsorted(cross))
        if t:
            require(z["tag"] == "crossed" and t + width == end)
            close(price, float(z["exit"]))
        else:
            require(z["tag"] == "mark")
    highest = possible = 0.0
    line = float(z["level"])
    size = abs(e - float(z["stop"]))
    arm = z["arm"]
    watch = int(z["watch"])
    found = seen = acted = False
    kind = "terminal" if watch else "none"

    def reached(field, dt):
        return 0 < int(z[field]) <= dt

    for j, b in enumerate(tape):
        dt = int(b[0]) + width
        if dt % 900 or dt >= end or b[5] <= 0:
            continue
        first = j + 1 - 900 // width
        if first < 0 or tape[first, 0] != dt - 900:
            continue
        mark = val(b[4], dt)
        previous = highest
        highest = max(highest, mark)
        if mark > 0:
            t, x = following(j + 1)
            if t:
                possible = max(possible, min(mark, val(x, t, True)))
        managed = (
            reached("be", dt)
            or reached("active", dt)
            or reached("due", dt)
            or reached("part", dt)
        )
        second = bool(watch and dt == watch + 900)
        if not second and (
            found or managed or previous < 0.50 * price_risk - 1.0e-10 or mark <= 0
        ):
            continue
        prev = first - 900 // width
        if (
            prev < 0
            or dt - 1800 <= start
            or tape[prev, 0] != dt - 1800
            or tape[first - 1, 5] <= 0
        ):
            continue
        left = tape[prev:first]
        right = tape[first : j + 1]
        left = left[left[:, 5] > 0]
        right = right[right[:, 5] > 0]
        limit = min(left[:, 3]) if d == 1 else max(left[:, 2])
        extreme = min(right[:, 3]) if d == 1 else max(right[:, 2])
        high = max(right[:, 2])
        low = min(right[:, 3])
        weak = bool(
            d * (b[4] - limit) < 0
            and d * (b[4] - right[0, 1]) < 0
            and d * (b[4] - (high + low) / 2) <= 0
        )
        if not second:
            if not weak:
                continue
            require(dt == watch and not found)
            found = True
            close(float(z["watch_net"]), mark)
            close(float(z["watch_peak"]), previous)
            close(float(z["watch_carry"]), sum(c for stamp, c in carry if stamp < dt))
            close(float(z["watch_fees"]), u * e * fee)
            close(float(z["entry_room"]), d * (b[4] - e) / size)
            close(float(z["line_room"]), d * (b[4] - line) / size)
            require(int(z["touched"]) == int(d * (extreme - line) <= 0))
        else:
            seen = True
            require(found and int(z["next_at"]) == dt and int(z["followed"]) == weak)
            close(float(z["next_net"]), mark)
            close(float(z["next_room"]), d * (b[4] - line) / size)
            require(int(z["next_touch"]) == int(d * (extreme - line) <= 0))
            # Original clock defense also wins if this candle schedules a cut.
            managed = managed or (dt % 14400 == 0 and d * (b[4] - e) <= -0.5 * size)
            kind = (
                "managed"
                if managed
                else "nonpositive"
                if mark <= 0
                else "confirmed"
                if weak
                else "unconfirmed"
            )
        if request == dt:
            require(mark > 0 and not managed and not acted)
            acted = True
            close(mark, float(z["first_mark"]))
            close(previous, float(z["first_high"]))
            if bank:
                require(bank == part == t + width and z["trim"] == "harvest")
                close(partial, x)
            else:
                require(z["tag"] in ("gap_stop", "mark"))
    if watch and not seen and watch + 900 < end:
        kind = "missing"
    require(
        found == bool(watch) and seen == bool(int(z["next_at"])) and kind == z["state"]
    )
    should = watch if arm in ("half", "runner") else 0
    if (arm == "confirm" and kind == "confirmed") or (
        arm == "wait" and kind in ("confirmed", "unconfirmed")
    ):
        should = watch + 900
    require(should == request and acted == bool(request) and (not bank or request))
    if int(z["wanted_at"]):
        require(bank and float(z["wanted"]) == 0)
        if arm == "runner":
            require(int(z["followed"]) and int(z["wanted_at"]) == watch + 900)
        else:
            require(int(z["wanted_at"]) == bank)
    close(highest, float(z["observed"]))
    close(possible, float(z["available"]))


def collate(k, before, links):
    for items in zip(before, *links, strict=True):
        ref = items[0]
        row = dict(zip(("pool", "entry_rule", "window", "mode"), k[:-1], strict=True))
        row.update(
            {
                a: ref[a]
                for a in (
                    "s",
                    "side",
                    "start",
                    "t",
                    "lots",
                    "watch",
                    "state",
                    "watch_net",
                    "watch_peak",
                    "watch_carry",
                    "watch_fees",
                    "entry_room",
                    "line_room",
                    "touched",
                    "next_net",
                    "next_at",
                    "next_room",
                    "next_touch",
                    "followed",
                )
            }
        )
        row["guard"] = float(ref["net"])
        for arm, z in zip(ARMS[1:], items[1:], strict=True):
            require(
                all(
                    z[field] == ref[field]
                    for field in ("s", "t", "start", "lots", "fill", "watch", "state")
                )
            )
            close(float(z["prior"]), row["guard"])
            row[arm] = float(z["net"])
            row[arm + "_bank"] = int(z["bank"])
            if not int(ref["watch"]):
                close(row[arm], row["guard"])
        if not int(ref["watch"]):
            continue
        require(row["half_bank"] == row["runner_bank"])
        if ref["state"] == "confirmed":
            close(row["wait"], row["confirm"])
        else:
            close(row["confirm"], row["guard"])
        if ref["state"] not in ("confirmed", "unconfirmed"):
            close(row["wait"], row["guard"])
        row["delay_delta"] = row["wait"] - row["half"]
        row["filter_delta"] = row["confirm"] - row["wait"]
        row["floor_delta"] = row["runner"] - row["half"]
        yield row


def main(root, study, rolling, out, supplement=None):
    check()
    if supplement:
        from retest77_check_level import control, verify
        from retest77_line import ARMS as levels
        from retest77_line import check as check_level

        check_level()
        control(study, supplement)
        groups = (("line", levels),)
    else:
        match(root, study, rolling)
        groups = (("drive", ARMS), ("ref", ARMS))
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades = group(loadcsv(study / "trades.csv"))
    orders_log = group(loadcsv(study / "orders.csv"))
    months = group(loadcsv(study / "months.csv"))
    days = group(loadcsv(study / "days.csv"))
    pairs = group(loadcsv(study / "paired.csv"))
    changes = group(loadcsv(study / "changes.csv"))
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    rolls = loadcsv(rolling / "rolling.csv")
    if supplement:
        require(len(rolls) == 10602)
        rolls.extend(
            r
            for r in loadcsv(supplement / "rolling/rolling.csv")
            if r["arm"] == "guard"
        )
    require(
        len(raw) == len(accounts) == (368 if supplement else 920)
        and len(rolls) == (14136 if supplement else 17670)
    )
    checked = 0
    gates = []
    episodes = []
    for sample in POOLS:
        for w, ps, data, specs, lo, hi, modes in batches(
            root / "parent/baseline", root / "parent/outside", sample
        ):
            print(sample, w, flush=True)
            plans = {(p.s, p.t): p for p in ps}
            for entry, arms in groups:
                selection = "drive" if supplement else entry
                for mode, kw in modes.items():
                    for arm in arms:
                        k = sample, entry, w, mode, arm
                        x = accounts[k]
                        z = trades[k]
                        journal = orders_log[k]
                        orders(journal, len(z))
                        for event in journal:
                            if event["action"] == "pending":
                                q = plans[event["s"], int(event["decision"])]
                                require(
                                    keep(q, selection)
                                    and int(event["t"]) == q.t + kw.get("delay", 0)
                                )
                        require(len(z) == int(x["fills"]))
                        close(float(x["net"]), sum(float(r["net"]) for r in z))
                        close(float(x["net"]), sum(float(r["net"]) for r in months[k]))
                        if k in days:
                            close(float(x["net"]), float(days[k][-1]["equity"]) - 500)
                        for r in z:
                            p = plans[r["s"], int(r["t"])]
                            require(
                                keep(p, selection)
                                and lo <= p.t
                                and p.t + kw.get("delay", 0) <= int(r["start"])
                                and int(r["end"]) <= hi
                            )
                            close(float(r["entry"]), p.entry)
                            close(float(r["stop"]), p.stop)
                            ledger(r, specs[p.s], data[p.s], mode)
                            test_phase(dict(r, arm="extend"), data[p.s], mode)
                            if supplement:
                                verify(r, data[p.s], mode)
                                observe(
                                    dict(
                                        r,
                                        arm="confirm" if arm == "combined" else "guard",
                                    ),
                                    data[p.s],
                                    mode,
                                )
                            else:
                                observe(r, data[p.s], mode)
                            checked += 1
                        if arm == "guard":
                            base = accounts[k]
                            links = []
                            continue
                        y = impact[k]
                        original = base
                        attribution(x, original, y, changes[k], pairs[k])
                        links.append(pairs[k])
                        if not supplement and arm == ARMS[-1]:
                            episodes.extend(
                                collate(k, trades[k[:-1] + ("guard",)], links)
                            )
                        if w in ("full", "recent") and mode in ("base", "stress"):
                            tests = {
                                "positive": float(x["net"]) > 0,
                                "profit": float(y["gain"]) >= -1e-8,
                                "dd": float(x["dd"]) <= float(original["dd"]) + 1e-8,
                                "back": float(x["back"])
                                <= float(original["back"]) + 1e-8,
                                "worse": int(y["worse"]) == 0,
                                "fixed": int(y["fixed_worse"]) == 0,
                                "extra": int(y["new_loss"]) == 0,
                                "protected": int(x["tp_loss"]) == 0,
                                "budget": int(x["over"]) == 0,
                            }
                            gates.append(
                                dict(
                                    pool=sample,
                                    entry_rule=entry,
                                    window=w,
                                    mode=mode,
                                    arm=arm,
                                    **tests,
                                    passed=all(tests.values()),
                                )
                            )
    require(
        checked == sum(map(len, trades.values()))
        and len(gates) == (36 if supplement else 96)
    )
    out.mkdir()
    export(
        out / "summary.csv", list(bootstrap(rolls, months, groups[0][1], groups[0][0]))
    )
    export(out / "acceptance.csv", gates)
    if not supplement:
        export(out / "episodes.csv", episodes)
    counts = {
        "episodes": len(episodes),
        "changes": sum(map(len, changes.values())),
        "accounts": len(accounts),
        "fills": checked,
        "events": sum(map(len, orders_log.values())),
        "pairs": sum(map(len, pairs.values())),
        "rolling": len(rolls),
        "gates": len(gates),
    }
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
