"""Download only the pinned public OHLCV data set; no account or trading calls."""
import json,gzip,hashlib,time,urllib.request
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
REF="8706b1f5ac9697b11c997fa801010294f3f1f75a"
BASE="https://raw.githubusercontent.com/tx1ang0303-cloud/PA_MUSE_DATA/"+REF+"/history_2026-12-04/"
m=json.loads((ROOT/"history_manifest.json").read_text(encoding="utf8"))
raw=ROOT/"raw";raw.mkdir(exist_ok=True)
data=ROOT/"npz";data.mkdir(exist_ok=True)
steps={"1m":60000,"5m":300000,"15m":900000,"1H":3600000,"4H":14400000,"1D":86400000}
keys=[k for k in m["files"] if k.rsplit("_",1)[-1] in steps]
assert len(keys)==96
def file(key):
    f=raw/(key+".jsonl.gz")
    if not f.is_file():
        for i in range(4):
            try:
                req=urllib.request.Request(BASE+f.name,headers={"User-Agent":"PA-research-read-only"})
                with urllib.request.urlopen(req,timeout=40) as r:
                    z=r.read(30*1024*1024+1)
                if len(z)>30*1024*1024:raise ValueError("unexpected large file")
                a=f.with_suffix(".part");a.write_bytes(z);a.replace(f)
                break
            except Exception:
                if i==3:raise
                time.sleep(2**i)
    z=f.read_bytes()
    rows=np.array([json.loads(line) for line in gzip.decompress(z).splitlines()],dtype=np.float64)
    target=m["files"][key];step=steps[key.rsplit("_",1)[-1]]
    assert rows.ndim==2 and rows.shape==(target["n"],6),(key,rows.shape,target)
    t=rows[:,0].astype(np.int64)
    assert t[0]==target["first"] and t[-1]==target["last"]
    assert np.all(np.isfinite(rows)) and np.all(rows[:,0]==t) and np.all(rows[:,1:5]>0) and np.all(rows[:,5]>=0)
    assert np.all(rows[:,2]>=np.maximum(rows[:,1],rows[:,4])) and np.all(rows[:,3]<=np.minimum(rows[:,1],rows[:,4]))
    delta=np.diff(t)
    assert np.all(delta>0) and np.all(delta%step==0)
    assert not np.any((t+(8*3600000 if step==86400000 else 0))%step)
    np.savez_compressed(data/(key+".npz"),bars=rows)
    return key,dict(n=len(rows),first=int(t[0]),last=int(t[-1]),missing=int(np.sum(delta//step-1)),zero_vol=int(np.sum(rows[:,5]==0)),sha256=hashlib.sha256(z).hexdigest())
results={};errors={}
with ThreadPoolExecutor(max_workers=6) as pool:
    tasks={pool.submit(file,k):k for k in keys}
    for i,f in enumerate(as_completed(tasks),1):
        k=tasks[f]
        try:
            key,v=f.result();results[key]=v
            print(f"{i}/{len(keys)}",k,v["n"],"missing",v["missing"],flush=True)
        except Exception as exc:
            errors[k]=str(exc)[:250]
            print(f"{i}/{len(keys)} ERROR",k,str(exc)[:200],flush=True)
manifest={"ref":REF,"files":results,"errors":errors}
(ROOT/"validation.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
if errors:raise SystemExit(1)
