"""One opportunity per calendar weekday and paper. Independent extraction of 24 closed bars."""
from fractions import Fraction
import numpy as np
import pandas as pd
import binary_s604 as author
import fractions_s604 as peer
from source01 import require,SYMBOLS,YEARS,STEP
from c114_votes import first_damage,EVENTS

START = pd.Timestamp("2015-01-01")
STOP = pd.Timestamp("2021-12-31")
QUOTES = ["open","high","low","close","volume"]
NAMES = ("REF",*author.BRANCHES,"E_Q","E_HA","E_HB","E_HC","E_A","E_B","E_C")
ARM = ("CTRL",*NAMES)
IDS = tuple("S6-04:"+p for p in ARM)
FIELDS = ("ticker den source_id at bar state missing zero first_bad empty_mask quarter cross_w cross_z".split()
          +author.QUOTES+author.INDICES+[q+"_minute" for q in author.INDICES]
          +author.LEVELS+author.FLAGS+author.BRANCHES)


def indexed(b,dates):
    stamps=pd.DatetimeIndex(b.vremya)
    clock=dates.to_numpy()[:,None]+np.arange(600,840,10).astype("timedelta64[m]")[None,:]
    rows=stamps.get_indexer(clock.ravel()).reshape(len(dates),24)
    quotes=b[QUOTES].to_numpy(float)
    for d,idx in zip(dates,rows):
        tape=[(i,*quotes[n].tolist()) for i,n in enumerate(idx) if n>=0]
        yield d,idx.tolist(),author.solve(tape)


def chronological(b,dates):
    rows=enumerate(b[["vremya",*QUOTES]].itertuples(index=False,name=None))
    item=next(rows,None)
    for d in dates:
        origin=d+pd.Timedelta(hours=10)
        boundary=origin+24*STEP
        tape=[]
        ids=[-1]*24
        while item is not None and item[1][0]+STEP<=boundary:
            i,(when,*values)=item
            if when>=origin and (when-origin)%STEP==pd.Timedelta(0):
                slot=int((when-origin)//STEP)
                tape.append((slot,*values))
                ids[slot]=i
            item=next(rows,None)
        yield d,ids,peer.solve(tape)


def paper(ticker,b,dates,role):
    require(ticker in SYMBOLS and len(b) and not b.vremya.isna().any()
            and b.vremya.min()>=pd.Timestamp("2014-01-01") and b.vremya.max()+STEP<=STOP
            and first_damage({ticker:b}) is None,"invalid paper")
    source={"author":indexed,"independent":chronological}[role]
    for d,slots,r in source(b,dates):
        ident="S604|"+ticker+"|"+d.strftime("%Y%m%d")
        r.update(ticker=ticker,den=d,source_id=ident,at=d+pd.Timedelta(hours=14),bar=slots[-1])
        for k in author.INDICES:
            i=r.setdefault(k,-1)
            r[k+"_minute"]=610+10*i if i>=0 else -1
        for items,default in ((author.LEVELS,""),(author.FLAGS,False),(author.QUOTES,np.nan),
                              (["quarter"],-1),(["cross_w","cross_z"],0)):
            for k in items:
                r.setdefault(k,default)
        require(set(r)==set(FIELDS) and len(slots)==24 and slots.count(-1)==r["missing"],"inventory")
        yield r,(ident,*slots)


def generate(role,contexts,calendar):
    require(set(contexts)==set(SYMBOLS),"universe")
    dates=pd.DatetimeIndex(calendar)
    require(not dates.hasnans and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
            and dates.normalize().equals(dates) and dates.max()<STOP,"calendar")
    dates=dates[(dates>=START)&(dates.dayofweek<5)]
    rows,proof=[],[]
    for name in SYMBOLS:
        for record,trace in paper(name,contexts[name]["bars"],dates,role):
            rows.append(record)
            proof.append(trace)
    features=pd.DataFrame(rows,columns=FIELDS)
    require(len(features)==17*len(dates)>0 and features.source_id.is_unique,"coverage")
    return dict(opportunities=features,prefix=pd.DataFrame(proof,columns=["source_id",*(f"i{i}" for i in range(24))]))


def route(base,p,ref):
    require(p in NAMES[1:],"branch")
    f=base["opportunities"]
    name=p.removeprefix("E_")
    e=f.loc[f[name],["ticker","source_id","bar","at","den","F","M","U","f1"]].copy()
    require((e.bar>=0).all() and (e.F>0).all(),"incomplete")
    e=e.rename(columns=dict(den="signal_date",at="signal_time",F="L_star"))
    e["signal_start"]=e.signal_time-STEP
    e["admission_ready"]=True
    e["strategy"]="S6"
    e["reason"]=name
    e["Q0"]=np.nan
    e["session"]="DAY"
    level={"A":"M","B":"U","C":"f1"}.get(name)
    e["threshold"]=e[level].map(lambda x:str(Fraction(x))) if level else ""
    fields=[*EVENTS,"session","threshold"]
    parts=[e[fields]]
    if p.startswith("E_"):
        other=ref.loc[pd.to_datetime(ref.signal_date)>=START].copy()
        other["session"]="NIGHT"
        other["threshold"]=""
        parts.append(other[fields])
    events=pd.concat([x for x in parts if len(x)] or parts[:1],ignore_index=True)
    require(events.source_id.is_unique and not events.duplicated(["ticker","signal_time"]).any(),"ambiguous decision")
    return events.sort_values(["ticker","signal_time"]).reset_index(drop=True)
