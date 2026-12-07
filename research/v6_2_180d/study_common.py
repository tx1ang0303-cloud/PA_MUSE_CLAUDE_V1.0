"""Fixed research universe and chronological dates. All timestamps ms UTC."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import math
import numpy as np

ROOT=Path(__file__).resolve().parent
M=60000;F=5*M;Q=15*M;H=60*M;D=24*H
BJ=timezone(timedelta(hours=8));ET=ZoneInfo("America/New_York")
def bj(s):return int(datetime.fromisoformat(s).replace(tzinfo=BJ).timestamp()*1000)
START=bj("2026-07-06");COMMON=bj("2026-08-01");END=bj("2026-12-04")
PERIODS={"extended":(START,END),"common":(COMMON,END),"first61":(COMMON,bj("2026-10-01")),
         "october":(bj("2026-10-01"),bj("2026-11-01")),"last33":(bj("2026-11-01"),END)}
STOCKS=("SOXL","TQQQ","NVDA","TSLA","PLTR","MSTR","COIN","QQQ")
COINS=("ETH","LINK","BTC","SOL","XRP","AVAX","DOGE","BNB")
POOL=STOCKS+COINS
TICKS=dict.fromkeys(STOCKS,.01)|dict(zip(COINS,(.01,.001,.1,.01,.0001,.001,.00001,.01)))
UNITS=dict.fromkeys(STOCKS,.01)|{"TQQQ":.1,"ETH":.001,"LINK":.1,"BTC":.0001,"SOL":.01,"XRP":1.,"AVAX":.1,"DOGE":10.,"BNB":.01}
TF={"1m":M,"5m":F,"15m":Q,"1H":H,"4H":4*H,"1D":D}
HOLIDAYS={"2026-06-19","2026-07-03","2026-09-07","2026-11-26"}
EARLY={"2026-11-27"}
STRATEGIES=("A_proxy","B_proxy","C","D","E")
def load(sym,tf):
 with np.load(ROOT/"npz"/(sym+"-USDT-SWAP_"+tf+".npz"),allow_pickle=False) as z:return z["bars"]
def session(t):
 dt=datetime.fromtimestamp(t/1000,ET)
 if dt.weekday()>=5 or dt.date().isoformat() in HOLIDAYS:return None
 close=13 if dt.date().isoformat() in EARLY else 16
 close_ms=int(dt.replace(hour=close,minute=0,second=0,microsecond=0).timestamp()*1000)
 mins=dt.hour*60+dt.minute
 return close_ms-15*M if 585<=mins<close*60-60 else None
def ceil_tick(v,tick):return round(math.ceil(v/tick-1e-9)*tick,10)
def floor_tick(v,tick):return round(math.floor(v/tick+1e-9)*tick,10)
def rolling_mean(x,n):
 y=np.empty(len(x));y[:n-1]=np.nan
 s=np.r_[0,np.cumsum(x,dtype=np.float64)]
 y[n-1:]=(s[n:]-s[:-n])/n;return y
def ema(x,n):
 y=np.empty(len(x));y[0]=x[0];a=2/(n+1)
 for i in range(1,len(x)):y[i]=a*x[i]+(1-a)*y[i-1]
 return y
def atr(x,n=14):
 p=np.r_[x[0,4],x[:-1,4]]
 return rolling_mean(np.maximum(x[:,2],p)-np.minimum(x[:,3],p),n)
def first_for(sym,one):
 # 28 days are reserved for 160×4H, 23×daily and all micro indicators.
 begin=int(one[0,0])+28*D
 return max(START,((begin+Q-1)//Q)*Q)
