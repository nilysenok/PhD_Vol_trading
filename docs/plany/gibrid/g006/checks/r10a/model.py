"""R10A. Independent causal construction. No external I/O here."""
from math import log, fsum, isfinite, expm1
from decimal import Decimal as D, localcontext
import pandas as pd

NAMES="AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
LAGS=(5,22,63)
POL=("P0","A","B","C","V")
BASE=("E5","E22","E63")
AB=(("A","P0"),("B","A"),("C","B"),("C","V"))
BREAK=pd.Timestamp("2015-01-20")

def signal(bars):
    raw=[(k,o,c) for k,o,c in bars if 600<=k<=1100 and not k%10]
    assert len(set(k for k,o,c in raw))==len(raw)
    if not raw:return None,"no_day"
    if not any(k>=1080 for k,o,c in raw):return None,"no_late"
    if not all(isfinite(x) and x>0 for k,o,c in raw for x in (o,c)):return None,"invalid"
    sq=[(k>=1080, log(c/o)**2) for k,o,c in raw]
    a,b=(fsum(v for late,v in sq if late==part) for part in (False,True))
    total=fsum((a,b))
    if not total:return None,"zero"
    if abs(b-a)<1e-12*total:
        with localcontext() as ctx:
            ctx.prec=80
            early,late=(sum((D.from_float(float(c))/D.from_float(float(o))).ln()**2
                            for k,o,c in raw if (k>=1080)==part) for part in (False,True))
            return int(late>early),"ok"
    return int(b>a),"ok"

def features(name,calendar,series,bars):
    # Explicit queries need no row at or after their own date.
    assert sorted(set(calendar))==list(calendar)
    codes=[]; runs=[]; memory=[]; states=[]
    for i,t in enumerate(calendar):
        bit,reason=codes[-1] if i else (None,"unknown")
        last=runs[-1] if i else None
        past=runs[i-23] if i>=23 else None
        row=dict(ticker=name,t=t,d=calendar[i-1] if i else pd.NaT,M=int(bit is None),
                 Z=bit or 0,reason=reason,R=last,P=past,support=int(None not in (last,past)))
        for key,m in zip(BASE,LAGS):
            cells=memory[-m:]
            if len(cells)==m and None not in cells and fsum(cells)>0:
                row[key]=fsum(cells)/m; row[key+"_back"]=0
            else:
                usable=[v for v in memory if v is not None]
                mass=fsum(usable)
                row[key]=mass/len(usable) if mass else 1e-4
                row[key+"_back"]=1 if mass else 2
        states.append(row)
        if i==len(calendar)-1:break
        y=series[t]
        gap=name=="IRAO" and t==BREAK
        memory.append(y if isfinite(y) and y>=0 and not gap else None)
        codes.append((None,"unknown") if gap else signal(bars.get(t,())))
        bits=[v for v,k in codes[-5:]]
        runs.append(int(len(set(bits))==1) if None not in bits and len(bits)==5 else None)
    return states

def pair(states,rv,h):
    assert h in (1,5,22)
    for i,row in enumerate(states):
        tp=states[i+h]["t"] if i+h<len(states) else None
        yield dict(row,tp=tp,Y=None if tp is None else rv[tp])

def scores(row):
    anchor=row["E22"]
    a=[log(row[e]/anchor) for e in BASE]
    return tuple(row["Y"]/anchor*expm1(-x)+x if x else 0. for x in a)

def path(row):
    q=[(),(row["M"],)]
    if not row["M"]:
        z=row["Z"]
        q.append((0,z))
        if row["support"]:
            q.extend([(0,z,"R",row["R"]),(0,z,"P",row["P"])])
    return q

KEYS=[(),(0,),(1,)]+[(0,z) for z in range(2)]+[(0,z,l,x) for l in "RP" for z in range(2) for x in range(2)]

def book(pairs,cut):
    cells={k:[] for k in KEYS}
    for r in pairs:
        if r["tp"] is None or r["tp"]>=cut:continue
        assert r["t"]<r["tp"]
        if r["ticker"]=="IRAO" and r["tp"]==BREAK:continue
        s=scores(r)
        for k in path(r):cells[k].append(s)
    out={}
    for k,data in cells.items():
        parent=out[k[:2] if len(k)==4 else k[:-1]] if k else {"q":(0.,)*3,"idx":1}
        n=len(data)
        sums=tuple(fsum(v[j] for v in data) for j in range(3))
        q=tuple(fsum((s,22*b))/(n+22) for s,b in zip(sums,parent["q"]))
        out[k]=dict(n=n,sums=sums,q=q,idx=q.index(min(q)) if n>=22 else parent["idx"])
    return out

def predict(r,trained):
    keys=path(r)
    p,a=keys[:2]
    b=keys[2] if len(keys)>2 else a
    c,v=keys[3:] if len(keys)==5 else (b,b)
    answer=dict(r)
    for k,pol in zip((p,a,b,c,v),POL):
        j=trained[k]["idx"]
        answer[pol]=r[BASE[j]]
        answer[pol+"_idx"]=LAGS[j]
    return answer
