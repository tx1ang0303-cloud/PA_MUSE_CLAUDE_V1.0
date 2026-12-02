"""Independently total each realized leg; reconstruct equity, drawdown and per-order occupancy."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def check(output):
    def read(name):
        return json.loads((output/name).read_text(encoding="utf-8"))
    models=read("summary.json")
    orders=read("order_events.json")
    legs=read("exit_legs.json")
    for scenario,total in models.items():
        rows=orders[scenario]
        table={(r["sym"],r["side"],r["tier"],r["placed"]):r for r in rows}
        assert len(rows)==len(table)==total["counters"]["placed"]
        timeline=defaultdict(list)
        qty=defaultdict(float)
        pnl=defaultdict(float)
        for leg in legs[scenario]:
            key=leg["sym"],leg["side"],leg["tier"],leg["placed"]
            q=table[key]
            price=q["plan"]["entry"]
            assert q["placed"]<q["fill"]<=leg["time"]<=q["end"]
            gross=q["sign"]*(leg["price"]-price)*leg["units"]
            fee=leg["units"]*price*q["plan"]["cw" if leg["kind"].startswith("TP") else "cl"]
            assert math.isclose(gross-fee,leg["net"],abs_tol=1e-9)
            timeline[leg["time"]].append(gross-fee)
            qty[key]+=leg["units"]
            pnl[key]+=gross-fee
        equity=high=500.
        dd=ddp=0.
        for t in sorted(timeline):
            equity+=math.fsum(timeline[t])
            high=max(high,equity)
            dd=max(dd,high-equity)
            ddp=max(ddp,100*(1-equity/high))
        for key,q in table.items():
            assert math.isclose(q["net"],pnl[key],abs_tol=1e-8)
            if q["fill"] and q["end"]:
                assert math.isclose(q["units"],qty[key],rel_tol=1e-9,abs_tol=1e-8)
            elif not q["fill"]:
                assert not qty[key]
        assert math.isclose(total["realized_including_open"],equity-500,abs_tol=1e-7)
        assert math.isclose(total["drawdown"],dd,abs_tol=1e-8)
        assert math.isclose(total["drawdown_pct"],ddp,abs_tol=1e-8)
        assert sum(q["fill"]>0 for q in rows)==total["total"]["count"]+total["open_at_end"]
        assert sum(q["status"]=="pending" for q in rows)==total["working_at_end"]
    return len(models)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    print(f"Verified {check(parser.parse_args().output)} scenarios.")
