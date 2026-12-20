"""Descriptive decomposition after the two frozen books have agreed."""
import json
from collections import Counter
from fractions import Fraction
from math import fsum
import numpy as np
import pandas as pd
from source_s602 import NAMES
from screen_s602 import PAIRS,EXTRA,require,checked


def check_placement(f,prefix):
    require(f.source_id.equals(prefix.source_id),"prefix keys")
    data=[]
    for row,trace in zip(f.itertuples(),prefix.itertuples()):
        slots=list(map(int,trace.slots.split(",")))
        require(len(slots)==47 and slots.count(-1)==row.missing and slots[-1]==row.bar,"slot record")
        cells=json.loads(trace.placements)
        require(len(cells)==35*int(row.ALL),"placement count")
        if not row.ALL:
            continue
        moved=0
        modes={}
        for j,(slot,a,b,weight) in enumerate(cells,12):
            q=Fraction(weight)
            require(slot==j and q>0,"slot weight")
            moved+=int(a!=b)
            for tag,index in zip("TZ",(a,b)):
                for method,amount in [("T",1),("B",q)]:
                    k=method+tag+("_M" if j<30 else "_L")
                    modes.setdefault(k,Counter())[index]+=amount
        label=dict(part=row.part,moved=moved,changed=moved>0)
        for k,v in modes.items():
            maximum=max(v.values())
            tied=[p for p in v if v[p]==maximum]
            require(int(getattr(row,k))==min(tied) and getattr(row,k+"_ties")==len(tied),"placement mode")
            label[k+"_ties"]=int(len(tied)>1)
            label[k+"_split"]=int(min(tied)<=0 and 2*sum(w for p,w in v.items() if p>0)>sum(v.values()))
        data.append(label)
    if not data:
        return pd.DataFrame(columns=["part","n","moved","changed"])
    return pd.DataFrame(data).assign(n=1).groupby("part",as_index=False).sum()


def attributed(f,d):
    x=f.copy()
    by={}
    t=d["T"].copy()
    t["day"]=pd.to_datetime(t.entry).dt.normalize()
    for i,name in enumerate(NAMES):
        r=d["F"].loc[d["F"].path==name].reset_index(drop=True)
        require(x.source_id.equals(r.source_id) and x.ticker.equals(r.i) and x.den.equals(r.den),"key match")
        book=t.loc[t.i==i,["t","day","net"]].rename(columns=dict(t="ticker",day="den"))
        book=book.astype({"ticker":object,"net":float})
        net=x[["ticker","den"]].merge(book,on=["ticker","den"],how="left",validate="one_to_one").net
        require(net.count()==len(book) and net.notna().equals(x["fill_"+name]),"money attachment")
        x["net_"+name]=net.fillna(0.)
        by[name]=r
    return x,by


def compare_paths(f,by):
    records=[]
    for a,b in PAIRS+EXTRA:
        l,r=by[a],by[b]
        x,y=f["fill_"+a],f["fill_"+b]
        joint=x&y
        for k in ("entry","exit","price"):
            require(l.loc[joint,k].equals(r.loc[joint,k]),"changed common "+k)
        require((abs(f.loc[joint,"net_"+a]-f.loc[joint,"net_"+b])<=2e-12).all(),"common amount")
        reason=np.select([joint,~f.ALL&y,x&~f[b],y&~f[a],x&~r.selected,y&~l.selected,x,y],
                         ["common","other_grid","a_permit","b_permit","a_free","b_free","a_fill","b_fill"],
                         default="idle")
        for (part,label),h in f.groupby([f.part,reason]):
            records.append(dict(a=a,b=b,part=part,group=label,n=len(h),days=h.den.nunique(),
                    symbols=h.ticker.nunique(),entries_a=int(h["fill_"+a].sum()),
                    entries_b=int(h["fill_"+b].sum()),net_a=fsum(h["net_"+a])*100/17,
                    net_b=fsum(h["net_"+b])*100/17))
    return pd.DataFrame(records)


def strata(x,keys):
    records=[]
    for part in ("R1","R2"):
        z=x.loc[x.part==part]
        for field,levels in keys.items():
            for value in levels:
                h=z[z[field]==value]
                row=dict(part=part,field=field,key=str(value),keys=len(h),dates=h.den.nunique(),
                         symbols=h.ticker.nunique())
                if field=="votes":
                    row.update(last_vote=int(h.last_vote.sum()),ninth=int((h.vote9>=0).sum()),
                            relative_bps=fsum(1e4*h.distance/h.U)/len(h) if len(h)>=5 else None,
                            exact_touch=int((h.L9==h.U).sum()))
                for name in NAMES:
                    row["raw_"+name]=int(h[name].sum())
                    row["bought_"+name]=int(h["fill_"+name].sum())
                    row["net_"+name]=fsum(h["net_"+name])*100/17
                records.append(row)
    return pd.DataFrame(records)


def describe(rights,prefix,primary):
    checked(rights)
    f=rights.assign(part=np.where(rights.den.dt.year<2019,"R1","R2"))
    traffic=check_placement(f,prefix)
    f,by=attributed(f,primary)
    x=f.loc[f.ALL].copy()
    x["cross"]=np.select([x.up==0,x.N],["never","positive"],default="returned")
    x["attempt"]=np.select([x.i<0,x.i==46,x.k<0,x.k==46,~x.N,x.C,x.C0==x.E],
                           ["none","late","no_return","late_return","below","cleared","touch"],default="short")
    x["vote_end"]=np.select([x.votes<9,x.last_vote],["no_majority","last"],default="early")
    x["turn"]=np.select([x.A,x.MA,x.N],["shift","already","minority"],default="below")
    keys=dict(cross=["never","returned","positive"],attempt=["none","late","no_return","late_return",
                "below","cleared","touch","short"],vote_end=["no_majority","last","early"],
              turn=["below","minority","already","shift"],votes=range(18))
    missing=f[~f.ALL].copy()
    missing["gap_kind"]=np.select([missing.state=="FLAT",missing.missing.eq(47),missing.missing.gt(0)],
                                  ["flat","none","partial"],default="zero")
    missing["first"]=np.select([missing.first_bad<0,missing.first_bad<12,missing.first_bad<30],
                               ["flat","G","M"],default="L")
    gaps=strata(missing,dict(gap_kind=["flat","none","partial","zero"],first=["flat","G","M","L"]))
    return dict(causes=compare_paths(f,by),signals=strata(x,keys),gaps=gaps,distribution=traffic)
