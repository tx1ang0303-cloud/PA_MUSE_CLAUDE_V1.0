"""Alternate fit using augmented regression. Trace both frozen decisions and actual cash."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from basis_fit import evidence
from basis_study import extension
from chain_study import iso
from compare import export, loadcsv
from pair_review import idx
from recent_inputs import SHIFT
from room_features import FEATURES
from room_transfer import ORIGINS, fitted
from runner_ledger import Valuation
from runner_paths import load
from verify_minute import require, same


def price(root, rows, labels, paths):
    bank = load(paths)
    seen = set()
    for fresh in (False, True):
        with StudyTape(root / "fresh" if fresh else root) as tape:
            book = Valuation(tape, bank)
            for row in rows:
                k = row["key"]
                if (row["panel"] == "fresh") != fresh or k not in labels:
                    continue
                e = bank["halves"][k]
                spec = tape.meta[row["symbol"]]
                q = float(2 * D(spec["minSz"]))
                v = book.quote("halves", k, q, 14, 0)
                u = q * float(spec["ctVal"]) * e["unit"]
                y = labels[k]
                require(
                    k not in seen
                    and int(y["entry"]) == e["entry_time"]
                    and int(y["settled"]) == e["exit_end"]
                    and row["stamp"] <= int(y["entry"])
                )
                seen.add(k)
                same(v.net / u, y["net_r"])
                same(book.quote("halves", k, q, 19, 5).net / u, y["hard"])
                require(int(y["green"]) == int(v.info["peak"] / u > 1e-8))
                require(int(y["first"]) == int(v.sales[0][3] == "first"))
    require(seen == labels.keys())


def alternate(train, labels, rows, calls, meta):
    observed = defaultdict(list)
    for x in rows:
        c = calls[x["key"]]
        stamp = x["stamp"]
        t = int(c["cutoff"])
        require(
            iso(t).endswith("01")
            and iso(t)[:7] == iso(stamp)[:7]
            and t % 86400 == 57600
            if stamp < SHIFT
            else t == SHIFT
        )
        require(
            t <= stamp
            and c["panel"] == x["panel"]
            and int(c["pattern"]) == x["pattern"]
        )
        observed[t].append(x)
    checks = []
    for t, test in sorted(observed.items()):
        used = []
        for x in train:
            k = x["key"]
            if (
                x["rank"] <= 12
                and x["n"] >= 15
                and k in labels
                and int(labels[k]["settled"]) < t
            ):
                require(x["stamp"] < t)
                used.append(x)
        n = len(used)
        for h in meta:
            if h["arm"] == "legacy" or int(h["cutoff"]) != t:
                continue
            require(
                int(h["count"]) == n
                and int(h["latest"])
                == max((int(labels[x["key"]]["settled"]) for x in used), default=0)
            )
            require(
                h["digest"]
                == sha256(
                    "\n".join(sorted(x["key"] for x in used)).encode()
                ).hexdigest()
            )
        if n < 100:
            require(
                all(
                    not any(
                        int(calls[x["key"]][a])
                        for a in ("closed", "current", "equation")
                    )
                    for x in test
                )
            )
            continue

        def vector(x):
            return [float(x[f]) for f in FEATURES]

        X = np.array([vector(x) for x in used])
        center = np.mean(X, axis=0)
        scale = np.maximum(0.1, np.std(X, axis=0))
        y = [labels[x["key"]] for x in used]
        Y = np.array(
            [
                [
                    int(u["dead"]),
                    1 - int(u["green"]),
                    np.clip(float(u["net_r"]), -2.0, 2.0),
                    int(u["first"]),
                ]
                for u in y
            ]
        )
        mean = np.mean(Y, axis=0)
        # Solve with the penalty as additional observations instead of normal equations.
        length = X.shape[1]
        b = np.linalg.lstsq(
            np.vstack(((X - center) / scale, (n**0.5 / 2) * np.eye(length))),
            np.vstack((Y - mean, np.zeros((length, 4)))),
            rcond=None,
        )[0]
        for x in test:
            r = calls[x["key"]]
            if x["n"] < 15:
                require(
                    not any(int(r[arm]) for arm in ("current", "closed", "equation"))
                )
                continue
            fail, closed, value, prob = (
                mean + ((np.array(vector(x)) - center) / scale) @ b
            )
            fail, closed, prob = np.clip([fail, closed, prob], 0.0, 1.0)
            for name, z in (
                ("current_risk", fail),
                ("closed_risk", closed),
                ("equation_risk", closed),
                ("current_value", value),
                ("closed_value", value),
                ("equation_value", prob),
            ):
                same(r[name], z)
            block = Y[[u["family"] == x["family"] for u in used]]
            pos = block[block[:, 3] == 1, 2]
            neg = block[block[:, 3] == 0, 2]
            eligible = (
                len(pos) >= 5
                and len(neg) >= 5
                and pos.mean() > 0 > neg.mean()
                and prob * pos.mean() + (1 - prob) * neg.mean() > 0
                and closed < mean[1]
            )
            require(
                int(r["current"]) == int(value > 0 and fail < mean[0])
                and int(r["closed"]) == int(value > 0 and closed < mean[1])
                and int(r["equation"]) == int(eligible)
            )
            require(
                int(r["rescue"])
                == int(int(r["legacy"]) or (int(r["closed"]) and eligible))
            )
        checks.append(
            {
                "cutoff": t,
                "n": n,
                "test": len(test),
                "latest": max(int(x["settled"]) for x in y),
            }
        )
    return checks


def parity(root, study):
    totals = []
    for name, ref, keys, columns in (
        (
            "accounts",
            "accounts",
            "start fee extra",
            "orders n net dd slots worst debit nav_back giveback flips first second breaches single total stock",
        ),
        ("monthly", "monthly", "start", "n net"),
        ("windows", "windows", "start end months fee extra", "n net"),
        (
            "trades",
            "paired",
            "key fee extra",
            "qty net:new time:entry_time end:new_end back:giveback peak",
        ),
    ):
        old = {}
        for x in loadcsv(root / (ref + "58.csv")):
            if (
                x["variant"] not in ("ny", "shared")
                or x["policy"] != "first_gain"
                or x["arm"] != "halves"
            ):
                continue
            k = x["variant"], x["sample"], *(x[f] for f in keys.split())
            require(k not in old)
            old[k] = x
        n = len(old)
        for x in loadcsv(study / (name + ".csv")):
            if x["panel"] not in ("ny", "shared") or x["arm"] != "legacy":
                continue
            key = x["panel"], x["pool"], *(x[f] for f in keys.split())
            base = old.pop(key)
            for field in columns.split():
                c = field.split(":")
                same(x[c[0]], base[c[-1]])
        require(n > 0 and not old)
        totals.append({"table": name, "n": n})
    return totals


def idle(rows, labels):
    periods = ORIGINS[6:14]
    require(iso(periods[0]) == "2025-08-01" and iso(periods[-1]) == "2026-03-01")
    for t in periods:
        candidates = [
            x
            for x in rows
            if x["panel"] == "ny" and int(x["rank"]) <= 12 and int(x["cutoff"]) == t
        ]
        plans = [x for x in candidates if int(x["pattern"])]
        valid = [labels[x["key"]] for x in plans if x["key"] in labels]
        yield {
            "start": iso(t),
            "raw": len(candidates),
            "pattern": len(plans),
            "legacy": sum(int(x["legacy"]) for x in plans),
            "closed": sum(int(x["closed"]) for x in plans),
            "triggered": len(valid),
            "green": sum(int(x["green"]) for x in valid),
            "first": sum(int(x["first"]) for x in valid),
            "profit": sum(float(x["net_r"]) > 0 for x in valid),
            "net_r": fsum(float(x["net_r"]) for x in valid),
            "hard": fsum(float(x["hard"]) for x in valid),
        }


def run(root, paths, fit, study, dest, expected=None):
    extension()
    dest.mkdir()
    rows = evidence(root)
    train, _ = fitted(root / "fit")
    calls = idx(loadcsv(fit / "calls.csv"), "key")
    labels = idx(loadcsv(fit / "labels.csv"), "key")
    price(root, rows, labels, paths)
    results = {
        "refit": alternate(train, labels, rows, calls, loadcsv(fit / "fit.csv")),
        "parity": parity(root, study),
        "idle": list(idle(calls.values(), labels)),
    }
    for name, v in results.items():
        export(dest / (name + ".csv"), v)
        print(name, len(v))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
