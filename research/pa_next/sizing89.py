"""Offline fixed-size sensitivity. Run next to verify89.py after --replay."""

import sys
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
import cluster89_engine as api
import cluster89_post as post
from channel82_run import record
from compare import export, loadcsv
from trend70_account import size
from triangle88_run import panels
from verify_minute import require
from wave71_audit import close


def main(dest):
    post.check()
    dest.mkdir()
    ctrl = {
        (r["window"], r["mode"], r["arm"]): r
        for f in ("books", "extra")
        for r in loadcsv(root / f / "accounts.csv")
        if r["pool"] == "joint"
    }
    ctx = post.Context()
    out = []
    trades = []
    for w, raw, d, specs, ideas, lo, hi, modes in panels(
        root / "replay/parent", root / "snapshot", "joint"
    ):
        if w not in ("full", "recent"):
            continue
        links = api.Links(raw)
        ps = api.selects(ideas)
        ps.update(ctx.select(w, ideas, links, lo, hi))
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            if mode not in ("base", "stress"):
                continue
            for arm, plans in ps.items():
                for exact in (0, 100, 200):
                    policy = post.route(arm) if arm in post.ARMS else arm
                    with patch.object(api, "size", partial(size, exact=exact)):
                        b = api.simulate(
                            plans, d, specs, rates, lo, hi, kw, policy, links
                        )
                    h = {
                        "pool": "joint",
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                        "exact": exact,
                    }
                    tabs = defaultdict(list)
                    record(tabs, h, b, d, lo, hi)
                    r = tabs["accounts"][0]
                    close(sum(t["net"] for t in b.trades), r["net"])
                    close(b.equity - 500, r["net"])
                    require(b.maxslots <= 5 and b.maxrisk <= 6.25 + 1e-8)
                    if exact:
                        require(all(t["lots"] == exact for t in b.trades))
                    else:
                        for f in (
                            "net",
                            "dd",
                            "fills",
                            "fee",
                            "back",
                            "be_loss",
                            "slots",
                        ):
                            close(float(ctrl[w, mode, arm][f]), float(r[f]))
                    for t in b.trades:
                        require(t["risk"] <= 1.25 + 1e-8)
                        close(t["lots"] * float(specs[t["s"]]["ctVal"]), t["u"])
                        trades.append(
                            dict(
                                **h,
                                **{
                                    f: t[f]
                                    for f in (
                                        "s",
                                        "side",
                                        "m",
                                        "start",
                                        "lots",
                                        "fill",
                                        "stop",
                                        "risk",
                                        "nominal",
                                        "net",
                                        "back",
                                    )
                                },
                            )
                        )
                    out.append(
                        dict(
                            **h,
                            **{
                                f: r[f]
                                for f in (
                                    "fills",
                                    "net",
                                    "dd",
                                    "back",
                                    "be_loss",
                                    "slots",
                                    "stock_net",
                                    "crypto_net",
                                )
                            },
                            ex2=api.summary(b)["ex2"],
                            rejected=b.reasons["budget"],
                        )
                    )
        if w == "recent":
            break
    require(len(out) == 228)
    export(dest / "sizing.csv", out)
    export(dest / "orders_filled.csv", trades)
    print(len(out), len(trades))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
