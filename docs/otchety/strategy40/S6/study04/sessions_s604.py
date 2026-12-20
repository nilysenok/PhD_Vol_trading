"""Aggregate entry competition and actual flow changes, excluding individual prices and dates."""
from math import fsum
import numpy as np
import pandas as pd
from coverage_s604 import NAMES,PAIRS,ADDED,EXITS,require


def calendar(frame):
    d=frame.copy()
    d["part"]=np.where(d.den.dt.year<2019,"R1","R2")
    d["late"]=d.opening.gt(d.den+pd.to_timedelta(np.where(d.session.eq("DAY"),850,1100),unit="m"))
    d["selected_late"]=d.selected&d.late
    d["early"]=d.triggered.notna()
    d["missing"]=d.selected&d.opening.isna()
    d["other_horizon"]=d.common.ne(d.own)
    d["zero_v"]=d.volume.eq(0.)&d.entry.notna()
    d["unclosed"]=d.entry.notna()&d.exit.isna()
    d["delayed"]=d.exit.gt(d.due)
    d["changed"]=d.active_at_1750.ne(d.active_at_1820)
    d["reasons"]=np.where(d.allowed,"","none")
    d["reasons"]=d["reasons"].astype(str)
    for k in ("live_day","sold","submitted","prior"):
        d.loc[d.allowed&d[k],"reasons"]+=k+"+"
    d.loc[d.selected,"reasons"]="selected"
    levels={"state":"state","execution":"reason own common","time":"own","priority":"reasons"}
    ans={}
    for name,spec in levels.items():
        records=[]
        keys=["path","part","session"]+spec.split()
        for key,x in d.groupby(keys,dropna=False):
            fills=x.loc[x.entry.notna()]
            records.append(dict(zip(keys,key),n=len(x),dates=x.den.nunique(),symbols=x.i.nunique(),
                          allowed=int(x.allowed.sum()),selected=int(x.selected.sum()),filled=len(fills),
                          fill_dates=fills.den.nunique(),fill_names=fills.i.nunique(),
                          wait_n=x.wait.count(),wait=fsum(x.wait.dropna()),paid_wait=fsum(fills.wait),
                          over6_open=int((x.over6&x.unclosed).sum()),
                          **{k:fsum(fills[k].dropna()) for k in ("gap","exit_gap","hold","delay","dividends",
                             "commission")},**{k:int(x[k].sum()) for k in ("late","selected_late","early","missing",
                             "changed","zero_v","unclosed","other_horizon","delayed","over6","beyond_time",
                             "closed_same","live_day","submitted","sold","prior")}))
        ans[name]=pd.DataFrame(records)
    return ans


def difference(a,b):
    x=a.entry.notna()
    y=b.entry.notna()
    same=(a.exit.eq(b.exit)|(a.exit.isna()&b.exit.isna()))
    return np.select([x&y&~a.entry.eq(b.entry),x&y&~same,x&y,x,y,a.allowed&b.allowed,
                      a.allowed,b.allowed],["changed_entry","changed_exit","same","only_a","only_b",
                      "unfilled","permit_a","permit_b"],default="idle")


def episode_lengths(day,night,ref):
    # Compare open positions by source purchase and by sales. Recurring changes are
    # allowed. End a chain at the first next decision where both ledgers are free.
    changed=day.selected|night.selected.ne(ref.selected)|night.entry.notna().ne(ref.entry.notna())
    blocked=day.live_day|day.prior|day.sold|ref.sold|ref.prior
    end=(~blocked)|day.i.ne(day.i.shift())
    chain=end.cumsum()
    start=changed.groupby(chain).cumsum()
    rank=changed.groupby(chain).cumcount()
    return np.select([start.eq(0),rank.eq(0),changed],["unaffected","start","consequence"],default="held")


def exchanges(F,T):
    joined={}
    stamps=T.copy()
    stamps["entry"]=pd.to_datetime(stamps.entry)
    for i,name in enumerate(NAMES):
        x=F[F.path==name].copy()
        t=stamps.loc[stamps.i==i,["t","entry","net","xs","fee","w5"]]
        t=t.astype({"t":object,"net":float})
        x=x.merge(t.rename(columns={"t":"i"}),on=["i","entry"],how="left",validate="many_to_one",sort=False)
        require(x.net.notna().equals(x.entry.notna()) and x.net.count()==len(t),"flow money")
        x["part"]=np.where(x.den.dt.year<2019,"R1","R2")
        for key,sub in x.groupby("session"):
            joined[name,key]=sub.reset_index(drop=True)
    records=[]
    def record(a,b,stage,r,s,episode):
        require(r.source_id.equals(s.source_id),"common grid")
        x=r.copy()
        x["kind"]=difference(r,s)
        x["episode"]=episode
        x["blocked_a"]=np.where(x.kind.eq("only_b"),r.reason,".")
        x["blocked_b"]=np.where(x.kind.eq("only_a"),s.reason,".")
        common=x.kind.eq("same")
        require((abs(r.net[common]-s.net[common])<=2e-12).all(),"common amount")
        for (part,label,cause,l,h),g in x.groupby(["part","kind","episode","blocked_a","blocked_b"]):
            row=dict(a=a,b=b,session=stage,part=part,group=label,chain=cause,reason_a=l,reason_b=h,n=len(g),
                     dates=g.den.nunique(),symbols=g.i.nunique())
            for name,tab in zip("ab",(r,s)):
                u=tab.loc[g.index]
                for field in ("allowed","selected","live_day","sold","prior","submitted"):
                    row[field+"_"+name]=int(u[field].sum())
                for field in ("net","fee","xs","w5"):
                    row[field+"_"+name]=fsum(u[field].dropna())
            records.append(row)
    for a,b in PAIRS:
        if (a,b) not in ADDED:
            record(a,b,"DAY",joined[a,"DAY"],joined[b,"DAY"],"all")
        if a.startswith("E_") and b!="REF":
            record(a,b,"NIGHT",joined[a,"NIGHT"],joined[b,"NIGHT"],"all")
    for a in NAMES[12:]:
        day,night,ref=joined[a,"DAY"],joined[a,"NIGHT"],joined["REF","NIGHT"]
        require(day.source_id.equals(ref.source_id) and not (day.selected&night.selected).any(),
                "day night conflict")
        record(a,"REF","NIGHT",night,ref,episode_lengths(day,night,ref))
    return pd.DataFrame(records)
