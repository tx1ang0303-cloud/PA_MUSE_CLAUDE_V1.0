"""Independent audit of exported cash, streaks, controls, outcomes and paired arrival paths."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from chain_inputs import END as OLD_END
from chain_inputs import START as OLD_START
from chain_study import iso
from compare import loadcsv
from depth_extract import DELAYS
from entry_rules import POLICIES
from entry_sources import END, START
from entry_study import FEES, starts
from entry_verify import loss_groups
from lock_audit import verify_book
from verify_minute import require, same


def sums(a):
    return math.fsum(float(r["net"]) for r in a)


def queue(d, grades, *, labels=("focus", "defend", "upgrade"), gate="defend"):
    results = {}
    for policy in labels:

        def read(kind):
            return loadcsv(d / (policy + "_" + kind + ".csv"))

        pairs, attempts, fills = read("paired"), read("requests"), read("fills")
        if policy == "focus":
            control = [v for v in fills if v["mode"] == "fifo"]
        if policy == "upgrade":
            require(control == [v for v in fills if v["mode"] == "fifo"])
            clean = {v["key"]: int(v[gate]) for v in grades}
            require(
                all(clean[v["old"]] == 0 and clean[v["new"]] == 1 for v in attempts)
            )
        require([int(r["seed"]) for r in pairs] == list(range(30)))
        for r in attempts:
            require(
                int(r["old_score"]) < int(r["new_score"])
                and int(r["ack"]) == int(r["start"]) + 60
            )
            for k in ("risk", "margin"):
                require(
                    0 <= float(r[k]) <= float(r["request_" + k]) <= float(r["old_" + k])
                )
        for r in pairs:
            seed = r["seed"]
            requests = [v for v in attempts if v["seed"] == seed]
            require(len(requests) == int(r["requests"]))
            types = Counter(v["outcome"] for v in requests)
            for key in ("confirmed", "missed", "uncertain"):
                require(types[key] == int(r[key]))
            for name in ("fifo", "swap"):
                subset = [v for v in fills if v["seed"] == seed and v["mode"] == name]
                seen = {v["key"] for v in subset}
                require(len(seen) == len(subset) == int(r[name + "_n"]))
                same(sums(subset), r[name + "_net"])
                same(sums(v for v in subset if float(v["net"]) < 0), r[name + "_debit"])
                require(
                    int(r[name + "_slots"]) <= 5
                    and float(r[name + "_risk"]) <= 0.012500001
                )
            for v in requests:
                if v["outcome"] != "uncertain":
                    require(v["old"] not in seen)
                if v["outcome"] != "confirmed":
                    require(v["new"] not in seen)
            same(float(r["swap_net"]) - float(r["fifo_net"]), r["delta"])
        delta = [float(r["delta"]) for r in pairs]
        results[policy] = dict(
            seeds=len(pairs),
            attempts=len(attempts),
            outcomes=Counter(v["outcome"] for v in attempts),
            unique=len(set((r["old"], r["new"]) for r in attempts)),
            better=sum(v > 1e-8 for v in delta),
            worse=sum(v < -1e-8 for v in delta),
            more_drawdown=sum(
                float(r["swap_dd"]) > float(r["fifo_dd"]) + 1e-8 for r in pairs
            ),
            more_losses=sum(
                float(r["swap_debit"]) < float(r["fifo_debit"]) - 1e-8 for r in pairs
            ),
            breaches=sum(
                int(r[m + "_breaches"]) for m in ("fifo", "swap") for r in pairs
            ),
            more_back=sum(
                float(r["swap_back"]) > float(r["fifo_back"]) + 1e-8 for r in pairs
            ),
            mean=math.fsum(delta) / len(pairs),
            minimum=min(delta),
            maximum=max(delta),
        )
        v = results[policy]
        v["screen"] = v["better"] > 0 and not any(
            v[k]
            for k in ("worse", "more_drawdown", "more_losses", "breaches", "more_back")
        )
    return results


def sample(
    d,
    q,
    prior=None,
    depth=None,
    *,
    exit_only=False,
    timing=False,
    impulse=False,
    bridge=False,
    follow=False,
    reach=False,
):
    require(not reach or follow)
    require(not follow or (timing and not impulse))
    policies = POLICIES
    if timing:
        if follow:
            from follow import ARRIVALS
            from follow import POLICIES as TIMES
        else:
            from timing import POLICIES as TIMES

        require(not exit_only)
        policies = TIMES
        if reach:
            from reach import ACCOUNT, QUEUE

            policies = tuple(ACCOUNT)
            ARRIVALS = tuple(QUEUE)
    if exit_only:
        from harvest import MODES

        policies = MODES
    fresh = depth is None
    bounds = (START, END) if fresh else (OLD_START, OLD_END)
    require(not bridge or (fresh and (impulse or follow)))
    if bridge and follow:
        from bridge_sources import END as upper
        from bridge_sources import START as lower

        bounds = (lower, upper)
    if impulse:
        from impulse import ARRIVALS
        from impulse import POLICIES as PRESSURE

        require(not exit_only and not timing)
        policies = PRESSURE
        if bridge:
            from bridge_sources import END as upper
            from bridge_sources import START as lower

            bounds = (lower, upper)
    results = json.loads((d / "summary.json").read_text())
    rolls = loadcsv(d / "starts.csv")
    shots = {}
    if not fresh:
        for rec in json.loads(depth.read_text()):
            v = rec["row"]
            for lag, shot in zip(DELAYS, rec["shots"], strict=True):
                shots[v["key"], v["rule"], v["leg"], lag] = shot
    expected = {
        f"{p}_{bp}_{lag}"
        for p in policies
        for bp in FEES
        for lag in ((0,) if fresh else (0, *DELAYS))
    }
    require(set(results) == expected)
    ticks = list(map(iso, starts(fresh, bridge)))
    require(len(rolls) == len(ticks) * len(policies) * len(FEES))
    checks = Counter()
    grades = loadcsv(d / "evidence.csv")
    for name, z in results.items():
        p, bp, lag = name.split("_")

        def read(k):
            return loadcsv(d / (name + "_" + k + ".csv"))

        orders, fills, book, groups = map(read, ("orders", "trades", "book", "runs"))
        if timing:
            allowed = {r["key"]: int(r["end"]) for r in grades if r[p]}
        else:
            allowed = {
                r["key"]: int(r["stamp"]) for r in grades if exit_only or int(r[p])
            }
        if exit_only and p == "drive":
            allowed = {r["key"]: int(r["stamp"]) for r in grades if int(r["strong"])}
        require(
            len(allowed) == z["signals"]
            and {r["key"] for r in orders} <= allowed.keys()
        )
        nets = defaultdict(float)
        week = [0.0] * (1 + (bounds[1] - bounds[0]) // 604800)
        for row in book:
            nets[row["key"]] += float(row["change"])
            week[(int(row["time"]) - bounds[0]) // 604800] += float(row["change"])
        require(
            len(nets) == len(fills) == z["n"] and set(nets) == {v["key"] for v in fills}
        )
        for r in fills:
            same(nets[r["key"]], r["net"])
        for w, r in zip(week, read("weeks"), strict=True):
            same(w, r["cash"])
        same(sums(fills), z["net"])
        same(sum(v for v in nets.values() if v < 0), z["debit"])
        same(min([0.0, *nets.values()]), z["min_trade"])
        cash = read("cash")
        same((float(cash[-1]["cash"]) if cash else 500), 500 + z["net"])
        same(
            max([500.0, *(float(v["cash"]) for v in cash)]) - 500 - z["net"], z["back"]
        )
        history = loss_groups(fills)
        require(z["max_run"] == max([0, *[r["streak"] for r in history]]))
        for a, b in zip(history, groups, strict=True):
            for key in a:
                same(a[key], b[key])
        if p in ("combined", "pause"):
            skipped = {v["key"] for v in read("skips")}
            pauses = {
                k
                for k, t in allowed.items()
                if any(r["time"] <= t < r["until"] for r in history)
            }
            require(
                pauses == skipped and not skipped.intersection(r["key"] for r in orders)
            )
        if int(lag):
            outcomes = verify_book(
                orders,
                fills,
                read("quotes"),
                shots,
                ACCOUNT[p][0] if reach else p if exit_only or timing else "staged",
                int(lag),
            )
            require(
                outcomes["fill"] == z["markets"]["stock"]["n"]
                and outcomes["insufficient"] == z["counts"].get("book_reject", 0)
            )
            checks["l2"] += sum(outcomes.values())
        else:
            days = read("daily")
            require(
                int(days[0]["time"]) == bounds[0] and int(days[-1]["time"]) == bounds[1]
            )
            same(days[-1]["nav"], 500 + z["net"])
            same(days[-1]["cash"], 500 + z["net"])
        if (exit_only or timing or (impulse and not bridge)) and p == policies[0]:
            for k in (
                "cash",
                "orders",
                "book",
                "peaks",
                "limits",
                "slots",
                "trades",
                "weeks",
                "runs",
                ("quotes" if int(lag) else "daily"),
            ):
                old = prior / f"focus_{bp}_{lag}_{k}.csv"
                require(
                    old.read_bytes() == (d / (name + "_" + k + ".csv")).read_bytes()
                )
                checks["reference"] += 1
        if not fresh and p == "focus" and not timing and not impulse:
            for k in (
                "cash",
                "orders",
                "book",
                "peaks",
                "limits",
                "slots",
                "trades",
                "weeks",
            ) + (("quotes",) if int(lag) else ()):
                old = prior / f"all_staged_{bp}_{lag}_{k}.csv"
                require(
                    old.read_bytes() == (d / (name + "_" + k + ".csv")).read_bytes()
                )
                checks["reference"] += 1
        require(
            z["counts"]["peak_slots"] <= 5
            and z["max_total"] <= 0.012500001
            and z["max_single"] <= 0.002500001
        )
        checks["accounts"] += 1
        checks["records"] += len(book)
    baseline = results[policies[0] + "_14_0"]
    gates = {}
    for p in policies:
        starts_win = {}
        filt = [r for r in rolls if r["policy"] == p]
        for bp in FEES:
            these = [r for r in filt if int(r["fee"]) == bp]
            require([r["start"] for r in these] == ticks)
            same(these[0]["net"], results[f"{p}_{bp}_0"]["net"])
            starts_win[str(bp)] = sum(float(r["net"]) > 0 for r in these)
        require(
            all(
                int(r["slots"]) <= 5
                and float(r["max_single"]) <= 0.002500001
                and float(r["max_total"]) <= 0.012500001
                for r in filt
            )
        )
        x = results[p + "_14_0"]
        selected = [r for k, r in results.items() if k.startswith(p + "_")]
        checks["starts"] += len(filt)
        tests = dict(
            positive=all(results[f"{p}_{bp}_0"]["net"] > 0 for bp in FEES),
            profitable_starts=starts_win["14"] == len(ticks),
            robust=(
                x["excluding_best"] > 0
                if fresh
                else all(m["excluding_best"] > 0 for m in x["markets"].values())
            ),
            lower=x["lower"] > 0,
            floors=not any(r["breaches"] for r in selected)
            and not any(int(r["breaches"]) for r in filt),
        )
        if exit_only or timing or impulse:
            tests.update(
                after_sale=all(v["first_loss"] == 0 for v in selected),
                no_cash_return=x["back"] <= 1e-8,
                no_green_loss=x["positive_to_loss"] == 0,
            )
        if p != policies[0]:
            if exit_only:
                tests.update(fewer=x["positive_to_loss"] < baseline["positive_to_loss"])
            tests.update(
                improved=x["net"] > baseline["net"],
                paired=x["difference"]["lower"] > 0,
                loss=x["debit"] >= baseline["debit"] - 1e-8,
                worst=x["min_trade"] >= baseline["min_trade"] - 1e-8,
                drawdown=x["dd"] <= baseline["dd"] + 1e-10,
                back=x["back"] <= baseline["back"] + 1e-8,
                streak=x["max_run"] <= baseline["max_run"],
            )
        gates[p] = dict(
            total=len(ticks), wins=starts_win, tests=tests, passed=all(tests.values())
        )
    if impulse:
        return dict(
            checks=checks,
            gates=gates,
            queue=queue(q, grades, labels=ARRIVALS, gate="impulse"),
        )
    if timing:
        return dict(
            checks=checks,
            gates=gates,
            queue=queue(
                q, grades, labels=ARRIVALS if follow else ("focus", "five", "hybrid")
            ),
        )
    if exit_only:
        return dict(checks=checks, gates=gates)
    return dict(checks=checks, gates=gates, queue=queue(q, grades))


def review(prior, depth, old, fresh, oq, fq, out):
    a = sample(old, oq, prior, depth)
    b = sample(fresh, fq)
    combined = {
        p: a["gates"][p]["passed"] and b["gates"][p]["passed"] for p in POLICIES
    }
    summary = dict(old=a, fresh=b, passed=combined)
    print(a["checks"], b["checks"], combined)
    with out.open("x") as f:
        json.dump(summary, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    import sys

    review(*map(Path, sys.argv[1:]))
