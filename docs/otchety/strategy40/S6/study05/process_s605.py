"""Saved inputs after agreement. No execution of candidate strategies."""
import json
from fractions import Fraction
from math import fsum
import numpy as np
import pandas as pd
from source_s605 import NAMES
from screen_s605 import PAIRS,PARTS,EXTRA,require,checked
from axes_s605 import changes
from components_s605 import components
from trace_s605 import defects
from fields_s605 import SINGLES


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
                for name in NAMES:
                    row["raw_"+name]=int(h[name].sum())
                    row["bought_"+name]=int(h["fill_"+name].sum())
                    row["net_"+name]=fsum(h["net_"+name])*100/17
                records.append(row)
    return pd.DataFrame(records)


def sign(a,b):
    return int(a>b)-int(a<b)


def paths(r,trail):
    w=Fraction(r.U)-Fraction(r.F)
    mid=Fraction(r.F)+w/2
    x34,y34,x,y,d0,d,w34,w45,w46=map(Fraction,
         (r.X34,r.Y34,r.X46,r.Y46,r.old,r.new,r.W34,r.W45,r.W46))
    gaps=[abs(Fraction(z[2])-Fraction(z[3])) for z in trail]
    return dict(order0=sign(x34,y34),order1=sign(x,y),width=sign(d,d0),
                over_b=(3*sign(r.C46,r.F)+sign(r.C46,r.LJ)),edge_b=sign(r.J,r.U),
                point_b=int(r.LJ==r.J),gap_b=sign(r.LJ,r.U),other_b=sign(r.J,r.F),
                au45=sign(r.C45,r.U),ad45=sign(Fraction(r.C45),w45),
                same_a=sign(Fraction(r.U),w34),average=sign(w46,w34),
                final_a=3*sign(r.C46,r.U)+sign(Fraction(r.C46),w46),
                final_b=3*sign(r.C46,r.U)+sign(r.C46,r.J),
                final_c=3*sign(x,mid)+sign(y,mid),
                path_c=sum(u>v for u,v in zip(gaps,gaps[1:])),
                rise_c=sum(u<v for u,v in zip(gaps,gaps[1:])),
                drop_sign=sign(Fraction(r.drop),0),enter_sign=sign(Fraction(r.enter),0))


def signals(x,prefix):
    subset=x.loc[x.ALL].copy().reset_index(drop=True)
    evidence=prefix.set_index("source_id")
    extra=pd.DataFrame([paths(r,json.loads(evidence.at[r.source_id,"trace"])) for r in subset.itertuples()])
    dims=dict(fall=[False,True],move=[-9,-1,0,1],zones=range(-4,5),out_only=[False,True])
    for k in "ABC":
        dims["side_"+k]=range(-4,5)
        dims["band_"+k]=range(3)
        for tag in ("first_","last_"):
            dims[tag+k]=[-1,*range(35,47)]
        for tag in ("up_","back_"):
            dims[tag+k]=range(8)
    for k in extra:
        dims[k]=sorted(extra[k].unique())
        subset[k]=extra[k]
    return strata(subset,dims)


def effects(f):
    result=[]
    for name in "ABCF":
        for part in PARTS:
            if name=="F":
                # Refusal of the common readiness condition, even if a single window was present.
                for k in SINGLES:
                    selected=f.loc[(f.part==part)&~f.ALL&f["local_"+k]]
                    result.append(dict(name=k,part=part,group="local",n=len(selected),dates=selected.den.nunique(),
                          papers=selected.ticker.nunique(),buys=int(selected.fill_REF.sum()),
                          net=fsum(selected.net_REF)*100/17))
                continue
            t=f[(f.part==part)&f.ALL].copy()
            labels={"A":["side_A","fall","move","band_A","first_A"],
                    "B":["side_B","first_B","band_B","back_B"],
                    "C":["side_C","c","s","no23_c","no23_s","out_only"]}[name]
            control={"A":"AF","B":"BF","C":"CG"}[name]
            for (key,h) in t.loc[t["fill_"+control]].groupby(labels):
                detail={col:fsum(float(Fraction(n)) for n in h[col])/len(h)
                        for col in ("h_"+name,"old","new","drop","enter","delta_X","delta_Y")}
                result.append(dict(name=control,part=part,group="/".join(map(str,key)),n=len(h),
                              dates=h.den.nunique(),papers=h.ticker.nunique(),buys=int(h["fill_"+name].sum()),
                              net=fsum(h["net_"+control])*100/17,**detail))
            omitted=f.loc[(f.part==part)&f.REF&~f[name]]
            reason=np.select([omitted.state.eq("NOT_READY"),omitted.state.eq("FLAT"),~omitted[name.lower()]],
                             ["gap","flat","no_conflict"],default="no_confirmation")
            for label,h in omitted.groupby(reason):
                result.append(dict(name=name,part=part,group=label,n=len(h),dates=h.den.nunique(),
                                   papers=h.ticker.nunique(),buys=int(h.fill_REF.sum()),net=fsum(h.net_REF)*100/17))
    return pd.DataFrame(result)


def describe(rights,prefix,primary,review,family,total):
    checked(rights)
    f=rights.assign(part=np.where(rights.den.dt.year<2019,"R1","R2"))
    detail,coverage=components(f,review["ranks"],primary,family)
    f,by=attributed(f,primary)
    omissions,grids=changes(family,total)
    h=review["holds"].copy()
    h["part"]=np.where(pd.to_datetime(h.entry).dt.year<2019,"R1","R2")
    counts=h.groupby(["path","part","days","over6","delayed","marked"]).size().reset_index(name="n")
    require(len(h)==len(primary["T"]),"holdings")
    return dict(omissions=omissions,masks=grids,gaps=defects(f,prefix),signals=signals(f,prefix),
                causes=compare_paths(f,by),effects=effects(f),orientation=coverage,matched=detail,
                sensitivity=primary["W"],duration=counts)
