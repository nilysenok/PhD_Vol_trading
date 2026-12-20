"""Audit signed time addresses and describe only price changes known by the actual opening."""
from fractions import Fraction as Q
from math import fsum,log
import numpy as np
import pandas as pd
from events_s606 import indexed,streamed,STEP,WEEKDAYS,require
from fields_s606 import PREFIX,QUOTES

LEVELS=("L","U","H","F","P","W8")
LEGS=("closing","before_open","open_gap","first","last","waiting","entry_gap")
RETRACE=("o_g","g_u","u_k","k_r","r_last")
OUT=["source_id","slot9","available","pre_session","W8","price",*LEGS,*RETRACE,
     *[tag+"_"+k for tag in ("decision","entry") for k in LEVELS]]


def increments(r,v,opening,c9):
    c=v[:,3]
    o=r.O
    require(o==v[0,0] and (r.C0,r.C1,r.C2,r.C8)==(c[0],c[1],c[2],c[8]),"close addresses")
    check=list(map(Q,r.trace.split(";")))
    total=weight=0
    for i,(_,h,l,close,volume) in enumerate(v):
        total+=(Q(h)+Q(l)+Q(close))*Q(volume)
        weight+=3*Q(volume)
        require(volume>0 and check[i]*weight==total,"exact VWAP")
    require(len(check)==9,"VWAP length")
    w=float(check[-1])
    pre=r.pre if r.prebar>=0 else r.P
    row=dict(source_id=r.source_id,slot9=c9 is not None,available=opening is not None,
             pre_session=r.prebar>=0,W8=w,price=opening,
             closing=log(r.P/r.old),before_open=log(pre/r.P),open_gap=log(o/pre),
             first=log(c[2]/o),last=log(c[8]/c[2]),waiting=None,entry_gap=None)
    if opening is not None:
        previous=c9 if c9 is not None else c[8]
        row.update(waiting=log(previous/c[8]),entry_gap=log(opening/previous))
        require(abs(fsum(row[k] for k in LEGS)-log(opening/r.old))<=2.e-12,"pretrade identity")
    row.update(dict.fromkeys(RETRACE))
    if r.C:
        require(0<=r.g<=r.u<r.k<r.r<=8,"return sequence")
        chain=[o,c[r.g],c[r.u],c[r.k],c[r.r],c[8]]
        for k,a,b in zip(RETRACE,chain,chain[1:]):
            row[k]=log(b/a)
        require(abs(fsum(row[k] for k in RETRACE)-log(c[8]/o))<=2.e-12,"return split")
        for station,same in (("g_u",r.g==r.u),("r_last",r.r==8)):
            if same:
                require(row[station]==0.,"zero length")
                row[station]=None
    for name in LEVELS:
        ref=w if name=="W8" else getattr(r,name)
        row["decision_"+name]=log(c[8]/ref)
        row["entry_"+name]=log(opening/ref) if opening is not None else None
    for name,price in (("decision",c[8]),("entry",opening)):
        if price is not None:
            # Compare the exact average even when the displayed logarithm rounds to zero.
            delta=Q(price)-check[-1]
            row[name+"_W8_side"]=int(delta>0)-int(delta<0)
    return row


def verify(rights,prefix,positions,role):
    require(list(prefix)==PREFIX and prefix.source_id.equals(rights.source_id),"prefix keys")
    clock=pd.DatetimeIndex(positions.vremya.dt.normalize().unique()).sort_values()
    rows=[]
    for ticker,group in positions.groupby("ticker"):
        times=pd.DatetimeIndex(group.vremya)
        values=group[QUOTES].to_numpy(float)
        where=(rights.ticker==ticker)
        f=rights.loc[where]
        indices=prefix.loc[where,PREFIX[1:]].to_numpy(dtype=int)
        dates=pd.DatetimeIndex(f.den)
        require(dates.equals(WEEKDAYS),"all opportunities")
        targets=dates+70*STEP
        addresses=times.get_indexer(targets)
        seen=times.get_indexer(targets-STEP)
        previous=pd.DatetimeIndex(f.own.dropna().unique())
        full={d:bool((times.get_indexer(d+pd.timedelta_range("10h",periods=47,freq="10min"))>=0).all())
              for d in previous}
        path=(indexed if role=="independent" else streamed)(group,dates,clock)
        for pos,(r,obs) in enumerate(zip(f.itertuples(),path)):
            d,e,p,last,pre,n,old,now=obs
            same=lambda x,y:x==y or pd.isna(x) and pd.isna(y)
            require(d==r.den and same(e,r.prior) and same(p,r.own) and
                    (last,pre,n,now[8])==(r.last,r.prebar,r.previous_count,r.bar) and
                    indices[pos].tolist()==old+now,"price clock")
            holes=sum(1<<j for j,i in enumerate(old+now) if i<0)
            zero=sum(1<<j for j,i in enumerate([*old,*now,last]) if i>=0 and values[i,4]==0.)
            require((r.gaps,r.zeros)==(holes,zero),"availability")
            if r.Q:
                require(not holes and not zero and p==e and last>=0 and r.P==values[last,3]
                        and r.old==values[old[-1],3] and (pre<0 or r.pre==values[pre,3]),"ready prefix")
                opening=values[addresses[pos],0] if addresses[pos]>=0 else None
                close=values[seen[pos],3] if seen[pos]>=0 else None
                item=increments(r,values[now],opening,close)
            else:
                item=dict(source_id=r.source_id,available=addresses[pos]>=0,slot9=seen[pos]>=0,pre_session=pre>=0)
            item.update(prior_incomplete=not full.get(p,False),after_old=old[-1]>=0 and last>old[-1])
            rows.append(item)
    require(len(rows)==len(rights),"ready count")
    result=pd.DataFrame(rows,columns=OUT+["decision_W8_side","entry_W8_side","prior_incomplete","after_old"])
    for k in result.columns[4:-2]:
        result[k]=result[k].astype(float)
    return result
