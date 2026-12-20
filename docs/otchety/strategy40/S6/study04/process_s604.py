"""Reconcile saved opportunities, prefix slots, execution and control exposure."""
from fractions import Fraction
from math import fsum,log
import numpy as np
import pandas as pd
from coverage_s604 import NAMES,PAIRS,EXITS,PARTS,require
from binary_s604 import INDICES
from direct_s604 import groups,omissions,clean


def check_trace(rights,prefix):
    require(rights.source_id.equals(prefix.source_id),"prefix keys")
    for row,p in zip(rights.itertuples(),prefix.itertuples(index=False,name=None)):
        slots=p[1:]
        valid=[x for x in slots if x>=0]
        zeros=[i for i in range(24) if (row.empty_mask>>i)&1]
        bad=sorted(zeros+[i for i,j in enumerate(slots) if j==-1])
        require(len(slots)==24 and slots.count(-1)==row.missing==24-len(valid)
                and sorted(set(valid))==valid and slots[-1]==row.bar and len(zeros)==row.zero
                and all(slots[i]>=0 for i in zeros) and row.first_bad==(bad[0] if bad else -1),"trace")
        require((row.state=="NOT_READY")==bool(bad) and (not row.Q or row.state=="READY"),"eligibility")
        for field in INDICES:
            i=getattr(row,field)
            stamp=getattr(row,field+"_minute")
            require((i==stamp==-1) or (12<=i<=23 and stamp==610+10*i and slots[i]>=0),"time")
        if row.state!="READY":
            continue
        require((row.a_high<0 or row.a_high>row.k>=12) and
                (row.b_high<0 or row.b_high>row.first_w>=21),"unknown high at confirmation")
        l,w,z=map(Fraction,(row.L,row.W,row.Z))
        require(row.both_internal==(l<min(w,z) and max(w,z)<row.U) and
                row.HB==(row.Q and l<w and row.C20<w<=row.C23) and
                row.ZB==(row.Q and l<z and row.C20<z<=row.C23),"weight disagreement")
        require(row.B==row.HB and row.C==row.HC and row.A==row.HA,"active membership")


def changes(family):
    rows=[]
    for key,line in family["rows"].items():
        prefix,pair,part,metric=key.split(":")
        require(prefix=="S6-04" and part in PARTS and metric in ("X","K"),"contrast")
        a,b=pair.split("~")
        require((a,b) in PAIRS,"pair")
        out=dict(a=a,b=b,part=part,metric=metric,active=len(PARTS[part]))
        for side,n in (("Y",7),("P",17)):
            axis=line[side]
            items=axis["changes"]
            require(len(set(items))==len(items) and all(type(i) is int and 0<=i<n and
                    (side!="Y" or 2015+i in PARTS[part]) for i in items),"omissions")
            require(items==[i for i,x in enumerate(axis["drop"]) if np.sign(x)!=np.sign(axis["total"])],
                    "change of sign")
            out[side]=len(items)
            out[side+"_changed"]=",".join(map(str,items))
        rows.append(out)
    require(len(rows)==100,"count")
    return pd.DataFrame(rows)


def matched_prices(f,e,F):
    """Check observed accelerated sales separately from lost next-day entries."""
    y=e.copy()
    y["floor"]=y.source_id.map(f.set_index("source_id").f1)
    y["below"]=np.where(y.path.str.endswith("C"),np.log(y.P.astype(float)/y.floor.astype(float))*1e4,np.nan)
    y["fee_band"]=np.select([y.opened_through.eq(True),y.positive.eq(True)],["through","spare"],default="thin")
    y["prior"]=y.source_id.map(f.set_index("source_id").a_before).where(y.path.str.endswith("A"),
                y.source_id.map(f.set_index("source_id").b_before).where(y.path.str.endswith("B"),False))
    t=y.source_id.map(f.set_index("source_id").k).where(y.path.str.endswith("A"),
               y.source_id.map(f.set_index("source_id").first_w))
    y["at_confirm"]=y.past_close.eq(t)&y.past_close.ge(0)
    y["later_high"]=y.past_high.ge(0)
    y["later_close"]=y.past_close.ge(0)&~y.at_confirm
    y["day_kept"]=y.clean.eq(True)&y.spare.eq(True)
    y["open_tail"]=y.sold_at.isna()
    y["without_carry"]=y.net.where(y.clean.eq(True),0.)
    y["closed_spare"]=y.net.where(y.day_kept,0.)
    y["available"]=y["known"].eq(True)&y.wait_high.eq(False)&y.wait_loss.eq(False)
    y["move"]=np.select([y.at_confirm,y.later_high|y.later_close,y.wait_high.eq(True)|y.wait_loss.eq(True),
                         y.opened_through.eq(True)|y.opened_under.eq(True),~y.available],
                        ["confirm","later","waiting","at_open","uncertain"],default="none")
    y["clean_known"]=y.clean.eq(True)&y.known.eq(True)
    output=[]
    for key in ("move","fee_band","spare","known","clean","over6","prior","wait_close","wait_break"):
        for (path,part,label),h in y.groupby(["path","part",key]):
            fields=("before delay remaining after_fee below net carry without_carry closed_spare prior at_confirm "
                    "later_high later_close wait_high wait_close wait_loss wait_break known opened_through opened_under "
                    "positive spare clean clean_known day_kept open_tail").split()
            output.append(dict(p=path,part=part,field=key,key=str(label),n=len(h),dates=h.den.nunique(),
                    symbols=h.ticker.nunique(),**{k:fsum(h[k].dropna()) for k in fields}))
    compare=[]
    for p,q in EXITS:
        left=F[F.path.eq(p)&F.session.eq("DAY")&F.entry.notna()].set_index("source_id")
        right=F[F.path.eq(q)&F.session.eq("DAY")&F.entry.notna()].set_index("source_id")
        a=left.join(right,how="inner",rsuffix="_passive")
        require(a.entry.equals(a.entry_passive) and a.price.equals(a.price_passive) and
                (a.exit_passive.isna()|a.exit.le(a.exit_passive)).all(),"paired flow")
        settled=a.exit.lt(a.exit_passive)
        equal=a.exit.eq(a.exit_passive)|(a.exit.isna()&a.exit_passive.isna())
        require((a.triggered.notna()|equal).all() and (a.triggered.isna()|a.due.lt(a.cap)).all(),
                "changed without signal")
        a["part"]=np.where(a.den.dt.year<2019,"R1","R2")
        a["status"]=np.select([a.exit_passive.isna(),a.triggered.isna(),equal,settled],
                          ["open","no_signal","same_sale","earlier"],default="unknown")
        a["proven"]=settled&(~a.part.eq("R1")|a.exit_passive.dt.year.lt(2019))
        for (part,label,flag),h in a.groupby(["part","status","proven"]):
            compare.append(dict(a=p,b=q,part=part,status=label,observed=flag,n=len(h),dates=h.den.nunique(),
                       symbols=h.i.nunique(),triggered=h.triggered.count(),
                       **{k:fsum(h[k]) for k in ("hold","delay","hold_passive","delay_passive",
                                                "dividends","dividends_passive","commission","commission_passive")}))
    return dict(motion=pd.DataFrame(output),acceleration=pd.DataFrame(compare))


def signals(ranks,f):
    """Full entry campaigns, with the marked edge for an entry in the earlier part."""
    x=f.copy()
    x["A_loss"]=np.select([~x.LO,x.late,x.below.ge(0)&x.middle.ge(0),x.below.ge(0),x.middle.ge(0)],
               ["outside","late","both","lower","upper"],default="retain")
    x["B_vote"]=np.select([~x.Q,x.HB&x.ZB,x.HB,x.ZB],["outside","both","HB","ZB"],default="none")
    x["B_inside"]=np.where(x.both_internal,"inside_","outside_")+x.B_vote
    def width(r):
        old=Fraction(r.u0)-Fraction(r.f0)
        new=Fraction(r.u1)-Fraction(r.f1)
        return "equal" if old==new else "wider" if old<new else "narrower"
    x["width"]=[width(r) if r.BOX else "outside" for r in x.itertuples()]
    x["C_edge"]=np.select([~x.BOX,x.HC,x.f1.gt(x.f0),x.u1.gt(x.u0)],
                    ["outside","up","low_only","high_only"],default="neither")
    x["C_equal"]=np.select([~x.BOX,x.f1.eq(x.f0)&x.u1.eq(x.u0),x.f1.eq(x.f0),x.u1.eq(x.u0)],
                    ["outside","both","low","high"],default="neither")
    lookup=ranks.loc[ranks.part!="R"].copy()
    lookup["den"]=pd.to_datetime(lookup.vhod).dt.normalize()
    for name in NAMES[1:12]:
        vals=lookup[lookup.path.eq(name)].set_index(["ticker","den"]).value
        x["net_"+name]=vals.reindex(pd.MultiIndex.from_frame(x[["ticker","den"]])).to_numpy()
        require(x["net_"+name].notna().equals(x["fill_"+name]),"support and amount")
    buckets=[]
    for key in ["state","first_bad","missing","zero","quarter","jump","late","A_loss","B_vote","B_inside",
                "width","C_edge","C_equal","both_internal",*INDICES]:
        for (part,label),h in x.groupby(["part",key]):
            data=dict(part=part,field=key,key=str(label),n=len(h),dates=h.den.nunique(),symbols=h.ticker.nunique())
            for name in NAMES[1:12]:
                data["raw_"+name]=int(h[name].sum())
                data["filled_"+name]=int(h["fill_"+name].sum())
                data["net_"+name]=fsum(h["net_"+name].dropna())
            buckets.append(data)
    return pd.DataFrame(buckets)


def describe(f,prefix,primary,review,family):
    check_trace(f,prefix)
    f=f.assign(part=np.where(f.den.dt.year<2019,"R1","R2"))
    e=review["effects"]
    ranks=review["ranks"]
    ledger=groups(e,f,ranks,primary,family,review["support"])
    return dict(**omissions(family,ledger),signals=signals(ranks,f),omissions=changes(family),
                clean=clean(e,review["panels"],family),**matched_prices(f,e,primary["F"]))
