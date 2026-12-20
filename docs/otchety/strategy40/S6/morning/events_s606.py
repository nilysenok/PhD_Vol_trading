"""Own windows and common previous date. Roles extract events by index or advancing clock."""
import numpy as np
import pandas as pd
import binary_s606
import fractions_s606
from fields_s606 import (BRANCHES,NAMES,ARM,IDS,QUOTES,CONTEXT,FIELDS,LEVELS,EVENTS_AT,PREFIX,blank)
from source01 import require,SYMBOLS,YEARS,STEP
from c114_votes import first_damage,EVENTS

START=pd.Timestamp("2015-01-01")
STOP=pd.Timestamp("2021-12-31")
ORIGIN=pd.Timedelta(hours=10)
WEEKDAYS=pd.bdate_range(START,STOP-pd.Timedelta(days=1))


def indexed(b,dates,all_days):
    times=pd.DatetimeIndex(b.vremya)
    own=times.normalize().unique()
    prev=all_days.searchsorted(dates)-1
    locs=own.searchsorted(dates)-1
    latest=times.searchsorted(dates)-1
    before=times.searchsorted(dates+ORIGIN-STEP,side="right")-1
    lastdays=own.take(np.maximum(locs,0))
    def lookup(ds,start,n):
        keys=ds.to_numpy()[:,None]+(600+np.arange(start,start+n)*10).astype("timedelta64[m]")[None,:]
        return times.get_indexer(keys.ravel()).reshape(len(ds),n)
    old=lookup(lastdays,41,6)
    old[locs<0]=-1
    now=lookup(dates,0,9)
    sizes=times.normalize().value_counts()
    for i,d in enumerate(dates):
        e=all_days[prev[i]] if prev[i]>=0 else pd.NaT
        p=lastdays[i] if locs[i]>=0 else pd.NaT
        pre=int(before[i]) if before[i]>latest[i] else -1
        yield d,e,p,int(latest[i]),pre,int(sizes.get(p,0)),old[i].tolist(),now[i].tolist()


def streamed(b,dates,all_days):
    rows=iter(enumerate(b.vremya))
    item=next(rows,None)
    union=iter(all_days)
    future=next(union,None)
    e=previous=pd.NaT
    today=None
    windows={}
    for d in dates:
        while future is not None and future<d:
            e=future
            future=next(union,None)
        until=d+69*STEP
        while item is not None and item[1]+STEP<=until:
            i,t=item
            day=t.normalize()
            if day!=today:
                if today is not None:
                    previous=today
                today=day
                windows={previous:windows.get(previous,[]),today:[]}
            windows[today].append((i,t))
            item=next(rows,None)
        p=today if today is not None and today<d else previous
        old=windows.get(p,[])
        current=windows.get(d,[])
        pre=[i for i,t in current if t+STEP<=d+ORIGIN]
        def addresses(data,base,first,n):
            slots=[-1]*n
            for j,t in data:
                m=(t-base)-ORIGIN
                if m%STEP==pd.Timedelta(0) and first<=m//STEP<first+n:
                    slots[m//STEP-first]=j
            return slots
        yield (d,e,p,old[-1][0] if old else -1,pre[-1] if pre else -1,len(old),
               addresses(old,p,41,6),addresses(current,d,0,9))


def paper(ticker,b,dates,all_days,role):
    times=pd.DatetimeIndex(b.vremya)
    require(ticker in SYMBOLS and len(b) and not times.hasnans and times.tz is None
            and times.min()>=pd.Timestamp("2014-01-01") and times.max()+STEP<=STOP
            and ((times+STEP)<=times.normalize()+pd.Timedelta(days=1)).all()
            and first_damage({ticker:b}) is None,"invalid paper")
    source,solver={"author":(indexed,binary_s606),"independent":(streamed,fractions_s606)}[role]
    values=b[QUOTES].to_numpy(float)
    for d,e,p,last,pre,size,old,now in source(b,dates,all_days):
        ident="S606|"+ticker+"|"+d.strftime("%Y%m%d")
        ids=old+now
        missing=sum(1<<j for j,k in enumerate(ids) if k<0)
        zero=sum(1<<j for j,k in enumerate([*ids,last]) if k>=0 and values[k,4]==0)
        causes=[("prior",pd.isna(e) or pd.isna(p) or p!=e),("prior_hole",-1 in old),
                ("open",now[0]<0),("initial",-1 in now[1:3]),("late",-1 in now[3:]),("volume",zero)]
        cause=next((k for k,yes in causes if yes),"")
        r=blank()
        if last>=0:
            r["P"]=float(values[last,3])
        if pre>=0:
            r["pre"]=float(values[pre,3])
        if old[-1]>=0:
            r["old"]=float(values[old[-1],3])
        if cause:
            r["state"]="NOT_READY"
        else:
            r.update(solver.solve(values[old,3].tolist(),values[now].tolist(),r["P"]))
            if r["state"]=="FLAT":
                cause="zone" if r["L"]==r["U"] else "range"
        r.update(ticker=ticker,den=d,source_id=ident,at=d+69*STEP,bar=now[8],prior=e,own=p,
                 last=last,prebar=pre,previous_count=size,previous_slots=6-old.count(-1),
                 cause=cause,gaps=missing,zeros=zero)
        for k in EVENTS_AT:
            r[k+"_minute"]=610+10*r[k] if r[k]!=-1 else -1
        require(set(r)==set(FIELDS) and r["Q"]==(r["state"]=="READY"),"event schema")
        yield r,(ident,*ids)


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
        for record,trace in paper(name,contexts[name]["bars"],WEEKDAYS,all_days,role):
            rows.append(record)
            proof.append(trace)
    features=pd.DataFrame(rows,columns=FIELDS).astype({k:float for k in LEVELS})
    require(len(features)==17*len(WEEKDAYS) and features.source_id.is_unique,"coverage")
    return dict(opportunities=features,prefix=pd.DataFrame(proof,columns=PREFIX))


def route(base,p,ref):
    require(p in NAMES[1:],"branch")
    f=base["opportunities"]
    name=p.removeprefix("E_")
    e=f.loc[f[name],["ticker","source_id","bar","at","den","L"]].copy()
    require((e.bar>=0).all() and (e.L>0).all(),"incomplete")
    e=e.rename(columns=dict(den="signal_date",at="signal_time",L="L_star"))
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
