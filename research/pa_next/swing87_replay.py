"""Fixed entry replay and account decomposition, separate from the simulator."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export, loadcsv
from failure85_time import replay as previous
from peers86_run import panels
from scale81_audit import group, key
from swing87_engine import STAGES, Swing, check, policy
from swing87_verify import audit_stops
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close


def frozen(p, r, rule, tick, tape, rates, hi):
    h = Swing(p, rule, tick, tuple(r[k] for k in ("lots", "u", "risk", "nominal")))
    begin = p.t + rule.delay
    i = tape[:, 0].searchsorted(begin)
    for t in range(begin, hi, rule.bar):
        available = i < len(tape) and tape[i, 0] == t
        h.step(t, tape[i] if available else None, rates.get(t, 0), t + rule.bar == hi)
        i += int(available)
        if h.tag:
            break
    require(h.start == r["start"])
    close(h.e, r["fill"])
    return h.ledger()


def fixed_rows(k, plans, old, data, specs, rates, hi, kw):
    rules = {arm: policy(arm, plans, kw) for arm in ("clock", *STAGES)}
    index = {(p.s, p.t): p for p in plans}
    for source in old:
        s = source["s"]
        p = index[s, int(source["t"])]
        r = {
            f: float(source[f])
            for f in (
                "lots",
                "u",
                "risk",
                "nominal",
                "fill",
                "net",
                "fees",
                "funding",
                "gross",
                "exit",
                "back",
                "peak",
                "floor",
            )
        }
        r.update({f: int(source[f]) for f in ("start", "end", "be", "part", "tp")})
        args = float(specs[s]["tickSz"]), data[s][0], rates[s], hi
        ref = previous(p, r, rules["clock"], *args)
        for f, v in r.items():
            close(v, ref[f])
        for arm in STAGES:
            if r["be"] and r["be"] < r["end"]:
                z = frozen(p, r, rules[arm], *args)
            else:
                z = dict(ref, moves="[]")
            n = audit_stops(dict(z, arm=arm), data[s], args[0], kw)
            require(z["end"] <= r["end"] or n > 0)
            if not n:
                close(z["net"], r["net"])
            yield dict(
                **k,
                arm=arm,
                s=s,
                t=p.t,
                side=p.side,
                m=p.m,
                fill=r["fill"],
                stop=p.stop,
                start=r["start"],
                lots=r["lots"],
                be=r["be"],
                original_tp=r["tp"],
                original_tag=ref["tag"],
                tag=z["tag"],
                end=z["end"],
                original_end=r["end"],
                old=r["net"],
                new=z["net"],
                change=z["net"] - r["net"],
                old_back=r["back"],
                new_back=z["back"],
                original_exit=r["exit"],
                exit=z["exit"],
                new_tp=z["tp"],
                moves=z["moves"],
                steps=n,
            )


def index(z):
    result = {(r["s"], int(r["t"])): r for r in z}
    require(len(result) == len(z))
    return result


def reconcile(tabs, head, arm, original, new, reference, fixed, summary):
    before, after = index(original), index(new)
    paired = index(fixed)
    removed = before.keys() - after.keys()
    added = after.keys() - before.keys()
    moved = 0
    for v, items in (("removed", original), ("added", new)):
        for r in items:
            i = r["s"], int(r["t"])
            if i not in (removed if v == "removed" else added):
                continue
            lookup = reference[i]
            if v == "removed":
                require(lookup["verdict"] == "pending")
            tabs["substitution"].append(
                dict(
                    **head,
                    arm=arm,
                    reason=lookup["verdict"],
                    prior_slots=lookup["slots_before"],
                    prior_open=lookup["opened"],
                    earlier=lookup["same"],
                    lowest=lookup["lowest"],
                    score=r["score"],
                    kind=v,
                    s=i[0],
                    t=i[1],
                    start=r["start"],
                    end=r["end"],
                    side=r["side"],
                    net=r["net"],
                )
            )
    if arm in (*STAGES, "gated"):
        require(paired.keys() == before.keys())
    for i, r in after.items():
        if i not in before:
            continue
        x = before[i]
        require(r["start"] == x["start"] and r["fill"] == x["fill"])
        if r["lots"] == x["lots"]:
            z = paired[i] if paired else x
            close(float(r["net"]), float(z["new"] if paired else x["net"]))
            require(int(r["end"]) == int(z["end"]))
        else:
            moved += 1
    exclude = -sum(float(r["net"]) for i, r in before.items() if i in removed)
    extra = sum(float(r["net"]) for i, r in after.items() if i in added)
    retained = sum(
        float(r["net"]) - float(before[i]["net"])
        for i, r in after.items()
        if i in before
    )
    delta = sum(float(r["net"]) for r in new) - sum(float(r["net"]) for r in original)
    close(delta, retained + exclude + extra)
    close(delta, float(summary["gain"]))
    direct = sum(r["change"] for r in fixed) if paired else exclude
    tabs["effects"].append(
        dict(
            **head,
            arm=arm,
            removed=len(removed),
            added=len(added),
            size=moved,
            excluded=exclude,
            extra=extra,
            common=retained,
            net=delta,
            fixed=direct,
            feedback=delta - direct,
            tightened=sum(r["steps"] > 0 for r in fixed),
            better=sum(r["change"] > 1e-8 for r in fixed),
            worse=sum(r["change"] < -1e-8 for r in fixed),
            caught=sum(max(0, r["change"]) for r in fixed),
            missed=-sum(min(0, r["change"]) for r in fixed),
            saved=sum(r["old_back"] - r["new_back"] for r in fixed),
        )
    )


def main(parent, minutes, source, dest):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    trades = group(loadcsv(source / "trades.csv"))
    decisions = group(loadcsv(source / "decisions.csv"))
    acc = {key(r): r for r in loadcsv(source / "accounts.csv")}
    changes = defaultdict(float)
    for r in loadcsv(source / "changes.csv"):
        if r["against"] == "clock":
            changes[key(r)] += float(r["gain"])
    for pool in POOLS:
        for w, raw, d, specs, universe, lo, hi, modes in panels(parent, minutes, pool):
            rates = {s: dict(f) for s, (_, f) in d.items()}
            for mode, kw in modes.items():
                head = {"pool": pool, "entry_rule": "drive", "window": w, "mode": mode}
                group0 = pool, "drive", w, mode
                old = trades[(*group0, "clock")]
                reference = index(decisions[(*group0, "clock")])
                pair = defaultdict(list)
                for r in fixed_rows(
                    head, universe.parents, old, d, specs, rates, hi, kw
                ):
                    pair[r["arm"]].append(r)
                    tabs["fixed"].append(r)
                for arm in ("veto", "busy", "queue", "permit", *STAGES, "gated"):
                    i = (*group0, arm)
                    use = pair["swing" if arm == "gated" else arm]
                    reconcile(
                        tabs,
                        head,
                        arm,
                        old,
                        trades[i],
                        reference,
                        use,
                        {"gain": changes[i]},
                    )
                    close(
                        tabs["effects"][-1]["net"],
                        float(acc[i]["net"]) - float(acc[(*group0, "clock")]["net"]),
                    )
            print(pool, w, flush=True)
    require(
        len(tabs["effects"]) == 1040
        and len(tabs["fixed"])
        == len(STAGES)
        * sum(int(r["fills"]) for r in acc.values() if r["arm"] == "clock")
    )
    for k, z in tabs.items():
        export(dest / (k + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
