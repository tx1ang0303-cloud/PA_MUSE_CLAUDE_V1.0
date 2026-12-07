"""Check native OHLC against aggregation of every complete set of 1m sub-bars."""
import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parent
out={}
for f in sorted((root/"npz").glob("*_1m.npz")):
 sym=f.name[:-7]
 a=np.load(f,allow_pickle=False)["bars"];t=a[:,0].astype("int64")
 item={}
 for period,k in (("5m",5),("15m",15),("1H",60),("4H",240),("1D",1440)):
  b=np.load(root/"npz"/(sym+"_"+period+".npz"),allow_pickle=False)["bars"]
  idx=np.searchsorted(t,b[:,0]);valid=(idx+k<=len(a))
  idx=idx[valid];b=b[valid];valid=(t[idx]==b[:,0])&(t[idx+k-1]==b[:,0]+(k-1)*60000)
  idx=idx[valid];b=b[valid]
  if not len(b):continue
  n=len(b);bad=big=0;worst=0.0
  for j in range(0,n,256):
   inds=idx[j:j+256,None]+np.arange(k)[None,:];q=a[inds];v=q[:,:,5]>0
   has=v.any(axis=1);mask=v|~has[:,None]
   first=mask.argmax(axis=1);last=k-1-mask[:,::-1].argmax(axis=1)
   rows=np.column_stack((q[np.arange(len(q)),first,1],np.max(q[:,:,2],axis=1,where=mask,initial=0),
     np.min(q[:,:,3],axis=1,where=mask,initial=np.inf),q[np.arange(len(q)),last,4]))
   expected=b[j:j+256,1:5]
   diff=np.max(np.abs(rows/expected-1),axis=1)
   bad+=int((diff>1e-9).sum());big+=int((diff>0.005).sum());worst=max(worst,float(diff.max()))
  item[period]=dict(compared=n,mismatch=bad,over_50bp=big,worst=worst)
 out[sym]=item
 print(sym,{k:(v["compared"],v["mismatch"],v["over_50bp"],round(v["worst"]*100,2)) for k,v in item.items()},flush=True)
(root/"alignment.json").write_text(json.dumps(out,indent=2),encoding="utf8")
