"""Separate overlapping trades from changed access to the joint portfolio."""

import sys
from pathlib import Path

from boost92_review import group
from compare import export
from pause95_review import matched
from ride96_trade import check
from trend70_data import date
from wave71_audit import close


def main(books, dest):
    check()
    dest.mkdir()
    rows = group(books, "trades")
    pair = group(books, "pairs")
    output = []
    summary = []
    for key, seq in rows.items():
        p, w, m, arm = key
        if p != "joint":
            continue
        info = {"pool": p, "window": w, "mode": m, "arm": arm}
        ctrl = "stock_base" if arm.startswith("stock_") else "base"
        a = matched(rows[(p, w, m, ctrl)])
        b = matched(seq)
        delta = 0
        for k in sorted(a.keys() | b.keys()):
            old = a.get(k)
            new = b.get(k)
            if old and new and not int(new["trigger"]) and new["net"] == old["net"]:
                continue
            z = old or new
            t = int(z["t"])
            before = float(old["net"]) if old else 0
            after = float(new["net"]) if new else 0
            delta += after - before
            # A position whose bar ends at decision time has already closed.
            held = sorted(r["s"] for r in seq if int(r["start"]) < t < int(r["end"]))
            state = "paired" if old and new else "lost" if old else "new"
            output.append(
                {
                    **info,
                    "s": z["s"],
                    "source": z["source"],
                    "initial": z["initial"],
                    "t": t,
                    "date": date(t),
                    "status": state,
                    "before": before,
                    "after": after,
                    "delta": after - before,
                    "trigger": new["trigger"] if new else "",
                    "old_end": old["end"] if old else "",
                    "new_end": new["end"] if new else "",
                    "held": " ".join(held),
                    "same": int(z["s"] in held),
                    "five": int(len(held) >= 5),
                }
            )
        comp = pair[key][0]
        close(
            delta,
            float(comp["common_delta"])
            + float(comp["new_net"])
            - float(comp["lost_net"]),
        )
        for market in ("both", "crypto", "stock"):
            ts = [z for z in seq if market == "both" or z["m"] == market]
            net = sorted([float(z["net"]) for z in ts], reverse=True)
            positive = [z for z in ts if float(z["peak"]) > 0]
            back = sum(float(z["back"]) for z in ts)
            peaks = sum(float(z["peak"]) for z in ts)
            tail = sum(float(z["net"]) for z in ts if float(z["peak"]) <= 0)
            close(sum(net), peaks - back + tail)
            summary.append(
                {
                    **info,
                    "market": market,
                    "fills": len(ts),
                    "net": sum(net),
                    "peak_sum": peaks,
                    "giveback": back,
                    "no_peak_net": tail,
                    "positive_peak": len(positive),
                    "net_ex5": sum(net[5:]),
                    "net_ex10": sum(net[10:]),
                    "lots100": sum(float(z["lots"]) >= 100 for z in ts),
                    "lots200": sum(float(z["lots"]) >= 200 for z in ts),
                }
            )
    export(dest / "paths.csv", output)
    export(dest / "markets.csv", summary)
    print(len(output), len(summary))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
