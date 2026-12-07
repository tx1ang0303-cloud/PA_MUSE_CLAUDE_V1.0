"""SOXL prior tests inside one completed 5-minute bar. Offline only.

python early_rule.py DATA_FOLDER OUTPUT_FOLDER
python early_rule.py DATA_FOLDER OUTPUT_FOLDER --middle close
The strict rule requires an entire intervening traded 15s bar to be outside
the one-tick test zone. The case-inspired variant requires an intervening
15s close outside, preserving two prior tests and an intervening traded bar.
Prices are in cents, times exclusive elapsed whole seconds.
"""
import argparse
from pathlib import Path
import csv
from collections import deque
from signal_layer import bars, orient, trend_at
import execution

FIELDS = ('signal_s','side','entry','stop','target','trend','signal_close',
          'level','w','first_s','middle_s','second_s','middle_mode')

def find_tests(micro, sign, level, middle):
    first=away=None
    for i,b in enumerate(micro):
        if not b[0]:
            continue
        low,_,close=orient(b,sign)
        touched=low<=level+1
        if first is None:
            if touched:
                first=i
        elif away is None:
            departure=low if middle=="full" else close
            if departure>level+1:
                away=i
        elif touched:
            return first,away,i
    return None

def generate(sec, middle='full'):
    assert middle in ('full','close')
    five,micro,fifteen=bars(sec,300),bars(sec,15),bars(sec,900)
    prev=None
    trs=deque(maxlen=14)
    out=[]
    for i,bar in enumerate(five):
        lo,hi,cl=bar
        if not lo:
            continue
        if prev is not None:
            trs.append(max(hi,prev)-min(lo,prev))
        prev=cl
        if len(trs)<14:
            continue
        w=max(1,(sum(trs)+69)//70)
        m=micro[i*20:(i+1)*20]
        end=(i+1)*300
        for s in (1,-1):
            low,high,close=orient(bar,s)
            if close<=low+1 or high-1<=low+1:
                continue
            test=find_tests(m,s,low,middle)
            if not test:
                continue
            t1,t2,t3=(i*300+(j+1)*15 for j in test)
            out.append(dict(signal_s=end,side='long' if s==1 else 'short',
                            entry=s*(low+1),stop=s*(low-w-1),target=s*(high-1),
                            trend=trend_at(fifteen,end),signal_close=cl,
                            level=s*low,w=w,first_s=t1,middle_s=t2,second_s=t3,
                            middle_mode=middle))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--middle',choices=('full','close'),default='full')
    args=p.parse_args()
    sec,meta=execution.load_seconds(args.data)
    rows=generate(sec,args.middle)
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'candidates_15s.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(args.middle,'candidates',len(rows))
    execution.run(args.data,args.out)

if __name__=='__main__':
    main()
