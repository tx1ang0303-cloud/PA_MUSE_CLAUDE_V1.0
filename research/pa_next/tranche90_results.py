"""Reconcile actual exits, opportunity costs, seasonal differences and all gates."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from cluster89_compare import typed
from cluster89_results import differences
from compare import export
from early83_run import compare
from swing87_more import strings
from swing87_results import assess, read
from tranche90_extra import check
from tranche90_more import MORE
from tranche90_windows import TASKS
from trend70_data import RECENT, START, date
from triangle88_results import markets
from verify_minute import require
from wave71_audit import close
from wave71_rank import DAY

FIELDS = ["pool", "window", "mode", "signal", "arm"]


def key(r):
    return tuple(r[k] for k in FIELDS)


def group(rows):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def delta(a, b):
    changes = [strings(x) for x in compare(typed(a), typed(b))]
    output = differences(changes, a, b)
    gain = sum(max(0, float(r["gain"])) for r in changes)
    lost = -sum(min(0, float(r["gain"])) for r in changes)
    close(output["gain"], gain - lost)
    return dict(**output, improved=gain, sacrificed=lost)


def main(books, extra, rolling, more, review, addition, dest):
    check()
    dest.mkdir()
    sets = (books, extra)

    def rows(n):
        return [r for path in sets for r in read(path, n)]

    tabs = defaultdict(list)
    raw = rows("accounts")
    accounts = {key(z): z for z in raw}
    require(len(raw) == len(accounts) == 124 * 37)
    months = group(rows("months"))
    fills = group(rows("trades"))
    rng = np.random.default_rng(83)
    draws = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, 24
    )[:, :22]
    for i, r in accounts.items():
        head = dict(zip(FIELDS, i, strict=True))
        _pool, w, mode, _signal, arm = i
        ismain = w in ("recent", "full") and mode in ("base", "stress")
        z = fills[i]
        m = months[i]
        require(len(z) == int(r["fills"]) and int(r["slots"]) <= 5)
        daily = defaultdict(float)
        for t in z:
            daily[date(int(t["start"]))] += float(t["net"])
            if float(t["net"]) < -1e-8 and (int(t["be"]) or int(t["profit"])):
                tabs["breach"].append(
                    {
                        k: t[k]
                        for k in FIELDS
                        + [
                            "s",
                            "start",
                            "end",
                            "side",
                            "fill",
                            "exit",
                            "tag",
                            "trim",
                            "price_risk",
                            "part",
                            "partial",
                            "half_net",
                            "funding",
                            "net",
                            "back",
                            "be",
                            "tp",
                            "profit",
                        ]
                    }
                )
        net = float(r["net"])
        close(net, sum(daily.values()))
        close(net, sum(float(t["net"]) for t in m))
        close(float(r["ex2"]), sum(sorted(daily.values())[:-2]))
        close(float(r["back"]), sum(float(t["back"]) for t in z))
        require(
            int(r["partial_loss"])
            == sum(int(t["profit"]) and float(t["net"]) < -1e-8 for t in z)
        )
        if w in ("full", "recent", "common"):
            tabs["markets"].extend(markets(z, head))
            for stage in ("before", "protected", "split"):
                seg = [
                    t
                    for t in z
                    if stage
                    == (
                        "split"
                        if int(t["tp"])
                        else "protected"
                        if int(t["be"])
                        else "before"
                    )
                ]
                tabs["stages"].append(
                    dict(
                        **head,
                        stage=stage,
                        fills=len(seg),
                        net=sum(float(t["net"]) for t in seg),
                        back=sum(float(t["back"]) for t in seg),
                        losses=sum(float(t["net"]) < -1e-8 for t in seg),
                    )
                )
        j = (*i[:-1], "base")
        if ismain:
            v = np.array([float(t["net"]) for t in m])
            b = np.array([float(t["net"]) for t in months[j]])
            require([t["month"] for t in m] == [t["month"] for t in months[j]])
            complete = slice(None, -1) if w == "full" else slice(1, -1)
            inc = (v - b)[complete]
            low = high = ""
            if w == "full":
                require(len(inc) == 22)
                low, high = np.percentile(inc[draws].sum(axis=1), [2.5, 97.5])
            else:
                require(len(inc) == 2)
            tabs["calendar"].append(
                dict(
                    **head,
                    complete=len(inc),
                    positive=sum(v[complete] > 1e-8),
                    total=v[complete].sum(),
                    median=np.median(v[complete]),
                    worst=min(v[complete]),
                    best=max(v[complete]),
                    delta=inc.sum(),
                    better=sum(inc > 1e-8),
                    worse=sum(inc < -1e-8),
                    low=low,
                    high=high,
                    partial=v.sum() - v[complete].sum(),
                )
            )
        if arm == "base":
            continue
        against = ["base"]
        if "_" in arm:
            against.append(arm.split("_")[0])
        for name in against:
            b = (*i[:-1], name)
            out = delta(fills[b], z)
            close(out["gain"], net - float(accounts[b]["net"]))
            tabs["impact"].append(dict(**head, against=name, **out))
            if not ismain:
                continue
            result = assess(r, accounts[b], z, fills[b])
            del result["passed"]
            result.update(
                ex2=float(r["ex2"]) > 1e-8,
                safe=int(r["be_loss"]) == 0,
                partial=int(r["partial_loss"]) == 0,
            )
            tabs["acceptance"].append(
                dict(
                    **head,
                    against=name,
                    **result,
                    passed=all(result.values()),
                    no_back=float(r["back"]) <= 1e-8,
                )
            )
    grouped = defaultdict(list)
    for r in read(rolling, "rolling") + read(more, "rolling"):
        grouped[r["pool"], r["mode"], r["signal"], r["arm"]].append(r)
    require(len(grouped) == 6 * (len(TASKS) + len(MORE)))
    exp = [date(t) for t in range(START, RECENT + 1, DAY)]
    for (p, m, s, k), seq in grouped.items():
        require([r["start"] for r in seq] == exp and len(seq) == 589)
        v = accounts[p, "recent", m, s, k]
        for col in seq[-1].keys() & v.keys():
            require(v[col] == seq[-1][col])
        prior = grouped[p, m, s, "base"]
        values = np.array([float(r["pct"]) for r in seq])
        delta_pct = values - np.array([float(r["pct"]) for r in prior])
        tabs["windows"].append(
            {
                "pool": p,
                "mode": m,
                "signal": s,
                "arm": k,
                "positive": sum(values > 1e-8),
                "median": np.median(values),
                "minimum": min(values),
                "better": sum(delta_pct > 1e-8),
                "worse": sum(delta_pct < -1e-8),
                "ex2": sum(min(float(r["net"]), float(r["ex2"])) > 1e-8 for r in seq),
                "be_loss": sum(int(r["be_loss"]) > 0 for r in seq),
                "partial_loss": sum(int(r["partial_loss"]) > 0 for r in seq),
                "max_dd": max(float(r["dd"]) for r in seq),
            }
        )
    for i in accounts:
        if i[0] != "paired" or i[1] != next(
            r["window"] for r in raw if r["pool"] == "paired"
        ):
            continue
        g = [r for j, r in accounts.items() if i[2:] == j[2:] and j[0] == "paired"]
        require(len(g) == 10)
        tabs["history"].append(
            dict(
                mode=i[2],
                signal=i[3],
                arm=i[4],
                positive=sum(float(r["net"]) > 1e-8 for r in g),
                **{
                    f: sum(float(r[f]) for r in g)
                    for f in (
                        "net",
                        "back",
                        "fills",
                        "be_loss",
                        "partial_loss",
                        "count_early",
                        "count_third",
                    )
                },
            )
        )
    checked = [r for d in (review, addition) for r in read(d, "review")]
    n = sum(len(z) for z in fills.values())
    require(
        n == sum(int(r["fills"]) for r in checked)
        and len(tabs["acceptance"]) == 44 * 12
    )
    tabs["audit"] = [
        dict(
            accounts=len(raw),
            trades=n,
            rolling=sum(map(len, grouped.values())),
            **{k: len(v) for k, v in tabs.items()},
        )
    ]
    for k, v in tabs.items():
        export(dest / (k + ".csv"), v)
    print(tabs["audit"])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
