"""Independent reconstruction of execution opportunities, cash, order state and attribution."""

import sys
from pathlib import Path

from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import test_phase
from protect80_alert import CASES, verify
from protect80_audit import breakdown, group, independent, key
from regime79_panel import panels
from retain76_audit import attribution, observe
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close, ledger, orders


def match(base, study):
    import csv

    for file in ("accounts.csv", "trades.csv"):

        def read(path):
            with path.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r["entry_rule"] == "drive" and r["arm"] == "guard":
                        yield r

        for x, y in zip(read(base / file), read(study / file), strict=True):
            align([x], [y])


def confirm(z, data, mode, tick, cache):
    a, f = data
    width = 60 if "minute" in mode else 900
    d, st, end, touch, part, be, active, probe, sent = map(
        int,
        (
            z[k]
            for k in (
                "side",
                "start",
                "end",
                "touch",
                "part",
                "be",
                "active",
                "probe",
                "sent",
            )
        ),
    )
    # Rebuild every candidate shadow line until the first touch.
    virtual = dict(
        z,
        arm="guard" if z["arm"] == "guard" else "trail",
        floor=z["line"],
        end=touch or end,
    )
    independent(virtual, data, mode, tick, cache)
    moves = [i.split("@") for i in z["revisions"].split("|") if i]
    hit = 0
    last = min(x for x in (part, be, active, end) if x)
    for j, (stamp, x) in enumerate(moves):
        start = int(stamp)
        finish = min(last, int(moves[j + 1][0])) if j + 1 < len(moves) else last
        left, right = a[:, 0].searchsorted([start, finish])
        block = a[left:right]
        if not len(block):
            continue
        mask = (block[:, 5] > 0) & (d * (block[:, 3 if d == 1 else 2] - float(x)) <= 0)
        if mask.any():
            hit = int(block[mask][0, 0]) + width
            break
    require(hit == touch)
    if not hit:
        require(not probe and not sent and not z["status"])
        return
    t = (hit + 899) // 900 * 900
    if t >= end:
        require(not probe and not sent and z["status"] == "incomplete")
        return
    require(t == probe)
    i, j = a[:, 0].searchsorted([t - 900, t])
    r = a[i:j]
    if (
        (r[:, 5] <= 0).any()
        or len(r) * width != 900
        or (be and be <= t)
        or (active and active <= t)
        or (part and part <= t)
    ):
        require(z["status"] == "cancel" and not sent)
        return
    c = r[-1, 4]
    e = float(z["fill"])
    if t % 14400 == 0 and d * (c - e) <= -abs(e - float(z["stop"])) / 2:
        require(z["status"] == "cancel" and not sent)
        return
    fee = 0.0019 if "stress" in mode else 0.0014
    carry = 0
    for ft, rate in f[f[:, 0].searchsorted(st + 1) : f[:, 0].searchsorted(t)]:
        b = a[:, 0].searchsorted(ft) - 1
        while a[b, 5] <= 0:
            b -= 1
        carry += a[b, 4] * rate
    net = float(z["u"]) * (d * (c - e - carry) - fee * (c + e))
    close(net, float(z["value"]))
    close(c, float(z["settle"]))
    if z["arm"] != "wait" and d * (c - float(z["line"])) > 0:
        expected = "recovered"
    elif z["arm"] == "green" and net <= 0:
        expected = "red"
    else:
        expected = "sent"
    require(z["status"] == expected and sent == (t if expected == "sent" else 0))
    if sent:
        require(int(z["cross"]) == sent and z["tag"] in ("crossed", "mark"))


def main(root, base, study, out):
    verify()
    match(base, study)
    groups = (("drive", CASES),)
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades = group(loadcsv(study / "trades.csv"))
    orders_log = group(loadcsv(study / "orders.csv"))
    months = group(loadcsv(study / "months.csv"))
    days = group(loadcsv(study / "days.csv"))
    pairs = group(loadcsv(study / "paired.csv"))
    changes = group(loadcsv(study / "changes.csv"))
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    require(len(raw) == len(accounts) == 416)
    checked = 0
    gates = []
    episodes = []
    for sample in POOLS:
        for w, ps, _, data, specs, lo, hi, modes in panels(
            root / "raw/baseline", root / "raw/outside", root / "fresh", sample
        ):
            cache = {}
            print(sample, w, flush=True)
            plans = {(p.s, p.t): p for p in ps}
            for entry, arms in groups:
                selection = entry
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
                            confirm(
                                r, data[p.s], mode, float(specs[p.s]["tickSz"]), cache
                            )
                            observe(dict(r, request="0", bank="0"), data[p.s], mode)
                            checked += 1
                        if arm == "guard":
                            continue
                        y = impact[k]
                        baseline = k[:-1] + ("guard",)
                        original = accounts[baseline]
                        attribution(x, original, y, changes[k], pairs[k])
                        episodes.extend(breakdown(k, trades[baseline], pairs[k], y))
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
    require(checked == sum(map(len, trades.values())) and len(gates) == 36)
    out.mkdir()
    export(out / "acceptance.csv", gates)
    export(out / "episodes.csv", episodes)
    counts = {
        "episodes": len(episodes),
        "changes": sum(map(len, changes.values())),
        "accounts": len(accounts),
        "fills": checked,
        "events": sum(map(len, orders_log.values())),
        "pairs": sum(map(len, pairs.values())),
        "gates": len(gates),
    }
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
