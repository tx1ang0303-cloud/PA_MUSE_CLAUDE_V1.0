"""Retest existing SOXL two-test range on separate RTH-only ledgers."""
from pathlib import Path
import argparse,json,sys
from datetime import datetime
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,required=True)
p.add_argument("dirs",nargs=2,type=Path)
a=p.parse_args()
sys.path.insert(0,str(Path(__file__).parent))
import execution as ex,early_rule
ex.FEES=(0,10,15)
result={}
for period,d in zip(("first30","last30"),a.dirs):
    sec,meta=ex.load_seconds(d)
    rows=early_rule.generate(sec,middle="close")
    for i,c in enumerate(rows):
        c.update(ex.labels(c),id=i)
    def rth(c):
        # Match the stock trend's original entry hours (opening buffer 15m,
        # no entries in the last 60m). Five-minute pending and holding caps
        # cannot reach the market close.
        x=datetime.fromtimestamp(ex.START.timestamp()+c["signal_s"],ex.ET)
        minute=x.hour*60+x.minute
        return c["session"]=="regular" and 585<=minute<(780 if x.strftime("%Y-%m-%d")=="2026-11-27" else 960)-60
    groups={"all":rows,"rth":list(filter(rth,rows)),
            "rth_neutral":[c for c in rows if rth(c) and c["trend"]=="neutral"]}
    result[period]={}
    for name,group in groups.items():
        tr=ex.simulate(sec,group,1)
        ex.validate_ledger(tr)
        stats={k:ex.stats(tr,k,"account") for k in ex.STOP_NAMES}
        result[period][name]=stats
        for k,s in stats.items():print(period,name,k,s["n"],s["realized"]["10"]["mean_bp"],flush=True)
a.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
