"""Saved inputs after agreement. No execution of candidate strategies."""
import json
from fractions import Fraction
from math import fsum
import numpy as np
import pandas as pd
from source_s603 import NAMES,INDICES
from screen_s603 import PAIRS,PARTS,EXTRA,require,checked
from matched_s603 import match


def check_trace(rights,prefix):
    require(rights.source_id.equals(prefix.source_id),"prefix keys")
    for row,p in zip(rights.itertuples(),prefix.itertuples()):
        slots=list(map(int,p.slots.split(",")))
        require(len(slots)==64 and slots[:17].count(-1)==row.e_missing and
                slots[17:].count(-1)==row.missing and slots[-1]==row.bar,"slot record")
        require(row.e==row.den-pd.offsets.BDay() and row.e.weekday()<5,"calendar")
        for field in INDICES:
            i=getattr(row,field)
            stamp=getattr(row,field+"_minute")
            require((i==stamp==-1) or (0<=i<=46 and stamp==610+10*i and slots[17+i]>=0),"time")
        trace=json.loads(p.trace)
        if row.j<0:
            require(not trace and not row.BOUNCE,"no breach")
            continue
        require(row.ALL and row.j<46 and len(trace)==47-row.j,"trace length")
        first={}
        v=money=plain=low=over=0
        weights=[]
        for i,(idx,t,w,a,b) in enumerate(trace,row.j):
            price,mass=Fraction(t),Fraction(w)
            require(i==idx and price>0 and mass>0,"term")
            money+=price*mass
            v+=mass
            weights.append(mass)
            low+=price<row.F
            over+=price>row.U
            plain+=price
            q,z=money/v,plain/(i-row.j+1)
            for label,x,flag in (("q",q,a),("z",z,b)):
                require(flag==int(x>row.U)-int(x<row.F),"exact boundary")
                if flag>0:
                    first.setdefault(label+"_above",i)
                if flag==0:
                    first.setdefault("first_"+label,i)
        require(all(getattr(row,k)==first.get(k,-1) for k in ("q_above","z_above","first_q","first_z")),
                "earliest hit")
        require(q==Fraction(row.q_exact) and z==Fraction(row.z_exact) and low==row.below and over==row.over
                and max(weights)/v==Fraction(row.max_share) and (row.q_side,row.z_side)==(a,b),"aggregates")


def matches(f,ranks,family,primary):
    from check_matched_s603 import components
    detail=components(f,ranks,primary,family["match"])
    require(match(f,ranks,"independent")==family["match"],"match from saved campaigns")
    data=[]
    for key,tests in family["match"].items():
        center,part=key.split("_")
        for exclusion,stats in tests.items():
            row=dict(center=center,part=part,exclusion=exclusion)
            for name,v in stats.items():
                if isinstance(v,dict):
                    row.update({name+"_"+k:x for k,x in v.items()})
                else:
                    row[name]=v
            if exclusion=="all":
                row.update(detail[center,part])
            data.append(row)
    require(len(data)==129,"D sensitivity")
    return pd.DataFrame(data)


def changes(family):
    rows=[]
    for key,line in family["rows"].items():
        prefix,pair,part,metric=key.split(":")
        require(prefix=="S6-03" and part in PARTS and metric in ("X","K"),"contrast")
        a,b=pair.split("~")
        require((a,b) in PAIRS,"pair")
        out=dict(a=a,b=b,part=part,metric=metric,active=len(PARTS[part]))
        for side,n in (("Y",7),("P",17)):
            items=line[side]["changes"]
            require(len(set(items))==len(items) and all(type(i) is int and 0<=i<n and
                    (side!="Y" or 2015+i in PARTS[part]) for i in items),"omissions")
            out[side]=len(items)
        rows.append(out)
    require(len(rows)==52,"count")
    return pd.DataFrame(rows)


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


def gaps(f):
    m=f.copy()
    for prefix,n in (("e_",17),("",47)):
        empty=m[prefix+"missing"]
        zero=m[prefix+"zero"]
        m[prefix+"kind"]=np.select([empty.eq(n),empty.gt(0)&zero.gt(0),empty.gt(0),zero.gt(0)],
                                          ["none","both","partial","zero"],default="full")
    m["joint"]=m.e_kind+"_"+m.kind
    m["week"]=np.where(m.den.dt.weekday.eq(0),"friday","weekday")
    m["prior"]=np.where(m.e_in_calendar,m.e_kind,"no_market")
    kinds=["none","both","partial","zero","full"]
    return strata(m,dict(e_kind=kinds,kind=kinds,joint=[a+"_"+b for a in kinds for b in kinds],
                  week=["friday","weekday"],prior=[*kinds,"no_market"],e_first_bad=range(-1,17),
                  first_bad=range(-1,47),state=["READY","FLAT","NOT_READY"]))


def signals(x):
    x["start"]=np.select([x.gap&x.lower,x.gap,x.lower],["both","open","close"],default="none")
    x["origin"]=np.select([x.last_only.eq(46),x.j.lt(0),x.inside.lt(0),~x.IN,x.UPPER],
                          ["late","none","no_inside","left_again","upper"],default="lower")
    x["reach"]=np.select([x.j.lt(0),x.middle.lt(0),x.above.ge(0)&(x.inside.lt(0)|x.above.lt(x.inside)),
                         x.B],["no_breach","low","jump","upper"],default="left_again")
    x["class_c"]=np.select([~x.BASE,x.C&x.EQ,x.C&x.z_side.lt(0),x.C,x.EQ&x.q_side.lt(0),x.EQ],
                          ["outside","both","C_low","C_high","EQ_low","EQ_high"],default="neither")
    x["length"]=np.where(x.j<0,0,47-x.j)
    x["side"]=np.select([x.j.lt(0),x.below.eq(x.length),x.over.eq(x.length),x.below.eq(0)&x.over.eq(0)],
                        ["none","below","over","in"],default="mixed")
    x["touch"]=np.select([x.C46.eq(x.F),x.C46.eq(x.U),x.distance.eq("1/2")],
                         ["F","U","middle"],default="other")
    x["friday"]=x.den.dt.weekday.eq(0)
    x["concentrated"]=x.max_share.map(lambda q:bool(q) and Fraction(q)>Fraction(1,2))
    keys=dict(start=["both","open","close","none"],origin=["late","none","no_inside","left_again","upper","lower"],
              reach=["no_breach","low","jump","upper","left_again"],quarter=range(-1,4),
              class_c=["outside","both","C_low","C_high","EQ_low","EQ_high","neither"],
              length=range(48),side=["none","below","over","in","mixed"],touch=["F","U","middle","other"],
              friday=[False,True],concentrated=[False,True])
    for name in INDICES:
        keys[name]=range(-1,47)
    return strata(x,keys)


def describe(rights,prefix,primary,ranks,family):
    checked(rights)
    check_trace(rights,prefix)
    f=rights.assign(part=np.where(rights.den.dt.year<2019,"R1","R2"))
    traffic=matches(f,ranks,family,primary)
    f,by=attributed(f,primary)
    return dict(causes=compare_paths(f,by),signals=signals(f.loc[f.ALL].copy()),gaps=gaps(f),
                matched=traffic,omissions=changes(family))
