"""Post-hoc explanatory fee sensitivity on the frozen signals. No new candidates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulation import *
SCENARIOS.update(low_fee=(4,2,0),zero_fee=(0,2,0))
markets={s:Market(s) for s in POOL}
plans={v:[] for v in STRATEGIES}
for s in POOL:
 a=json.loads(gzip.decompress((ROOT/"signals_proxy"/(s+".json.gz")).read_bytes()))
 for v in STRATEGIES:plans[v].extend(a["plans"][v])
out=[]
for typ,syms,mode in (("crypto",COINS,"all"),("stock",STOCKS,"rth")):
 for v in STRATEGIES:
  x=[r for r in plans[v] if r["sym"] in syms]
  for sc in ("low_fee","zero_fee"):
   r,tr=ledger(x,markets,COMMON,END,mode,sc)
   out.append(dict(market=typ,variant=v,session=mode,scenario=sc,**{k:v for k,v in r.items() if k not in ("daily","daily_R","by_symbol")}))
   print(typ,v,sc,r["n"],round(r["net"],2),round(r["mean_R"],3) if r["mean_R"] is not None else None,flush=True)
(ROOT/"fee_sensitivity.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
