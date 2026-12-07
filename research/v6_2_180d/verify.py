"""Reconcile exported ledgers against aggregates and candidate-set inclusion."""
import sys,math,json,gzip,hashlib
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_common import *
root=ROOT
checks=Counter();audit=json.loads((root/"alignment.json").read_text())
assert not any(v["mismatch"] for s in audit.values() for v in s.values())
checks["native_bars_rebuilt"]=sum(v["compared"] for s in audit.values() for v in s.values())
val=json.loads((root/"validation.json").read_text())
assert len(val["files"])==96 and not val["errors"]
checks["files"]=96;checks["1m_rows"]=sum(x["n"] for k,x in val["files"].items() if k.endswith("_1m"))
checks["missing_minutes"]=sum(x["missing"] for k,x in val["files"].items() if k.endswith("_1m"))
summary=json.loads((root/"summary.json").read_text());fill=json.loads(gzip.decompress((root/"fills.json.gz").read_bytes()))
for sym in POOL:
 d=json.loads(gzip.decompress((root/"signals_proxy"/(sym+".json.gz")).read_bytes()))
 def keys(v):return {(r["t"],r["sign"],r["entry"],r["sl"],r["tp"]) for r in d["plans"][v]}
 assert keys("A_proxy")<=keys("B_proxy")<=keys("C")
 for name,plans in d["plans"].items():
  for r in plans:
   assert d["begin"]<=r["t"]<END and r["t"]%M==0 and r["deadline"]>r["t"]
   assert r["sign"]*(r["entry"]-r["sl"])>0 and r["sign"]*(r["tp"]-r["entry"])>0
   checks["ordered_plans"]+=1
by=defaultdict(list)
for r in fill:
 assert r["t"]<=r["fill_t"]<=r["exit_t"]<r["free"]<=END
 assert r["fill_t"]<r["deadline"]
 rr=abs(r["entry"]-r["sl"])
 assert math.isclose(r["R"],r["net_unit"]/rr,abs_tol=1e-9)
 assert math.isclose(r["gross"],r["qty"]*r["gross_unit"],abs_tol=1e-7)
 assert math.isclose(r["net"],r["gross"]-r["fee"],abs_tol=1e-7)
 assert r["reserved"]<=r["risk_target"]+1e-7
 by[(r["market"],r["variant"],r["session"],r["scenario"])].append(r)
 checks["fill_checks"]+=1
for row in summary["results"]:
 if "symbol" in row or row["period"]!="common" or row["scenario"] not in ("base","stress"):continue
 xs=by[(row["market"],row["variant"],row["session"],row["scenario"])]
 assert len(xs)==row["n"] and sum(x["net"]>0 for x in xs)==row["wins"]
 assert math.isclose(sum(x["net"] for x in xs),row["net"],abs_tol=1e-7)
 if xs:assert math.isclose(sum(x["R"] for x in xs)/len(xs),row["mean_R"],abs_tol=1e-9)
 bysym=defaultdict(list)
 for x in xs:bysym[x["sym"]].append(x)
 for arr in bysym.values():
  arr.sort(key=lambda x:x["fill_t"])
  assert all(a["free"]<=b["fill_t"] for a,b in zip(arr,arr[1:]))
 checks["portfolio_summaries"]+=1
print(dict(checks))
(root/"review.json").write_text(json.dumps(dict(checks),indent=2),encoding="utf8")
