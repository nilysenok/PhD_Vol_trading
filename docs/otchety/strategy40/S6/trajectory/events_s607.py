"""S6-07 own closed M10 intervals. Coverage never depends on a later opening."""
import numpy as np
import pandas as pd
import binary_s607
import fractions_s607
from fields_s607 import BRANCHES,NAMES,ARM,IDS,QUOTES,FIELDS,LEVELS,PREFIX,blank
from source01 import require,SYMBOLS,YEARS,STEP
from c114_votes import first_damage,EVENTS

START=pd.Timestamp("2015-01-01")
STOP=pd.Timestamp("2021-12-31")
WEEKDAYS=pd.bdate_range(START,STOP-pd.Timedelta(days=1))


def indexed(b,dates):
    times=pd.DatetimeIndex(b.vremya)
    keys=dates.to_numpy()[:,None]+(600+np.arange(15)*10).astype("timedelta64[m]")[None,:]
    for d,indices in zip(dates,times.get_indexer(keys.ravel()).reshape(len(dates),15)):
        yield d,indices.tolist()


def streamed(b,dates):
    src=iter(enumerate(b.vremya))
    item=next(src,None)
    for d in dates:
        first=d+pd.Timedelta(hours=10)
        last=d+pd.Timedelta(hours=12,minutes=30)
        ids=[-1]*15
        while item is not None and item[1]+STEP<=last:
            i,t=item
            if t>=first and (t-first)%STEP==pd.Timedelta(0):
                ids[(t-first)//STEP]=i
            item=next(src,None)
        yield d,ids


def validate(r):
    require(set(r)==set(FIELDS),"event schema")
    q=r["Q"]
    require(q==(r["state"]=="READY" and r["C14"]>r["H2"]),"breakout")
    require(not any(r[k] for k in BRANCHES[1:]) or q,"right without Q")
    require(r["A"]==(r["AU"] and r["AL"])==(r["AP"] and r["straddle2"]),"nested A")
    require(not r["AS"] or r["AU"] or r["AL"],"width")
    require(not r["A"] or r["AS"],"contraction")
    require(r["B"]==(r["BH"] and r["BL"]) and
            (not r["B"] or min(r["close_break"],r["reach"])>0),"nested B")
    require(r["C"]==(r["CO"] and r["CH"]) and
            (not r["C"] or r["p2"]==3 and r["straddle1"] and r["straddle2"]),"nested C")
    require(not (r["AP"] and r["C"]) or r["A"],"intersection")
    require((1<=r["cell"]<=4)==q,"cell")


def paper(ticker,b,dates,role):
    times=pd.DatetimeIndex(b.vremya)
    values=b[QUOTES].to_numpy(float)
    require(ticker in SYMBOLS and len(b) and not times.hasnans and times.tz is None
            and times.is_monotonic_increasing and times.is_unique
            and times.min()>=pd.Timestamp("2014-01-01") and times.max()+STEP<=STOP
            and ((times+STEP)<=times.normalize()+pd.Timedelta(days=1)).all()
            and np.isfinite(values).all() and (values[:,:4]>0).all() and (values[:,4]>=0).all()
            and (values[:,1]>=values[:,[0,3]].max(axis=1)).all()
            and (values[:,2]<=values[:,[0,3]].min(axis=1)).all()
            and first_damage({ticker:b}) is None,"invalid paper")
    source,solver={"author":(indexed,binary_s607),"independent":(streamed,fractions_s607)}[role]
    for d,ids in source(b,dates):
        ident="S607|"+ticker+"|"+d.strftime("%Y%m%d")
        missing=sum(1<<j for j,k in enumerate(ids) if k<0)
        zero=sum(1<<j for j,k in enumerate(ids) if k>=0 and values[k,4]==0)
        box=ids[10:14]
        flat=-1 not in box and max(values[k,1] for k in box)==min(values[k,2] for k in box)
        cause=next((cause for i in range(15) for cause,mask in (
            ("missing",missing),("volume",zero),("range",int(flat)<<13)) if mask&(1<<i)),"")
        r=blank()
        if missing or zero:
            r.update(flat=bool(flat),state="NOT_READY")
        else:
            r.update(solver.solve(values[ids].tolist()))
            require(r["flat"]==flat,"flat range")
        r.update(ticker=ticker,den=d,source_id=ident,at=d+75*STEP,bar=ids[14],
                 cause=cause,gaps=missing,zeros=zero)
        validate(r)
        yield {name:r[name] for name in FIELDS},(ident,*ids)


def generate(role,contexts,calendar):
    require(set(contexts)==set(SYMBOLS),"universe")
    dates=pd.DatetimeIndex(calendar)
    require(not dates.hasnans and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
            and dates.normalize().equals(dates) and dates.max()<STOP,"calendar")
    all_days=pd.DatetimeIndex(sorted(set().union(*[
        set(ctx["bars"].vremya.dt.normalize().unique()) for ctx in contexts.values()])))
    require(all_days.equals(dates),"own union")
    rows,proof=[],[]
    for name in SYMBOLS:
        for record,trace in paper(name,contexts[name]["bars"],WEEKDAYS,role):
            rows.append(record)
            proof.append(trace)
    features=pd.DataFrame(rows,columns=FIELDS).astype({k:float for k in LEVELS})
    require(len(features)==17*len(WEEKDAYS) and features.source_id.is_unique,"coverage")
    return dict(opportunities=features,prefix=pd.DataFrame(proof,columns=PREFIX))


def route(base,p,ref):
    require(p in NAMES[1:],"branch")
    f=base["opportunities"]
    name=p.removeprefix("E_")
    e=f.loc[f[name],["ticker","source_id","bar","at","den","H2"]].copy()
    require((e.bar>=0).all() and (e.H2>0).all(),"incomplete")
    e=e.rename(columns=dict(den="signal_date",at="signal_time",H2="L_star"))
    e["signal_start"]=e.signal_time-STEP
    e["admission_ready"]=True
    e["strategy"]="S6"
    e["reason"]=name
    e["Q0"]=np.nan
    e["session"]="DAY"
    fields=[*EVENTS,"session"]
    parts=[e[fields]]
    if p.startswith("E_"):
        other=ref.loc[pd.to_datetime(ref.signal_date)>=START].copy()
        other["session"]="NIGHT"
        parts.append(other[fields])
    events=pd.concat([x for x in parts if len(x)] or parts[:1],ignore_index=True)
    require(events.source_id.is_unique and not events.duplicated(["ticker","signal_time"]).any(),"ambiguous decision")
    return events.sort_values(["ticker","signal_time"]).reset_index(drop=True)
