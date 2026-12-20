"""Re-establish each signed slot, the frozen average and prices available by the first fill."""
from fractions import Fraction as Q
from math import fsum,log
import numpy as np
import pandas as pd
from events_s607 import paper,STEP,WEEKDAYS,require
from fields_s607 import FIELDS,PREFIX,QUOTES

LEVELS=("H1","L1","H2","L2","W","C14")
LEGS=("first","early","late","breakout","waiting","entry_gap")
LEVEL_FIELDS=[k+"_"+s for k in ("decision","entry") for s in LEVELS]
FEATURES=["width","location","jump","w_position","c13_W","w_side","below_H2","below_W"]
HIGHS=["high1_flat","high2_flat","high1_only_flat","high2_only_flat"]
OUT=["source_id","slot15","available","price",*LEGS,*LEVEL_FIELDS,
     "entry_W_side","decision_W_side",*FEATURES,*HIGHS]


def sign(x):
    return int(x>0)-int(x<0)


def increments(r,v,opening,c15):
    require(len(v)==15 and r.O==v[0][0] and r.O14==v[14][0],"addresses")
    c=[Q(x[3]) for x in v]
    require(all(getattr(r,"C"+str(j))==c[j] for j in (5,9,13,14)),"closes")
    w=sum(Q(t[4])*sum(map(Q,t[1:4])) for t in v[:6])/(3*sum(Q(t[4]) for t in v[:6]))
    require(r.trace==f"{w.numerator}/{w.denominator}" and float(w)==r.W,"frozen average")
    marks="".join({0:"0",1:"+",-1:"-"}[sign(y-w)] for y in c[6:14])
    require(r.signs==marks and r.Q and c[14]>r.H2>r.L2,"signed path")
    upper,lower=Q(r.H2),Q(r.L2)
    width=upper-lower
    item=dict(source_id=r.source_id,available=opening is not None,slot15=c15 is not None,price=opening,
              first=log(c[5]/Q(r.O)),early=log(c[9]/c[5]),late=log(c[13]/c[9]),
              breakout=log(c[14]/c[13]),waiting=None,entry_gap=None,
              width=float(width/upper),location=float((c[13]-lower)/width),jump=float((c[14]-upper)/width),
              w_position=float((w-lower)/width),c13_W=log(c[13]/w),w_side=sign(c[13]-w))
    if opening is not None:
        prev=Q(c15) if c15 is not None else c[14]
        item.update(waiting=log(prev/c[14]) if c15 is not None else None,entry_gap=log(Q(opening)/prev),
                    below_H2=sign(Q(opening)-upper)<=0,below_W=sign(Q(opening)-w)<=0)
        require(abs(fsum(item[k] for k in LEGS if item[k] is not None)-log(opening/r.O))<2.e-12,"price legs")
    for tag,price in (("decision",c[14]),("entry",opening)):
        if price is not None:
            for k in LEVELS:
                item[tag+"_"+k]=log(Q(price)/(w if k=="W" else Q(getattr(r,k))))
            item[tag+"_W_side"]=sign(Q(price)-w)
    return item


def verify(rights,prefix,positions,role):
    require(list(prefix)==PREFIX and prefix.source_id.equals(rights.source_id),"prefix keys")
    other={"author":"independent","independent":"author"}[role]
    rows=[]
    for ticker,group in positions.groupby("ticker"):
        times=pd.DatetimeIndex(group.vremya)
        values=group[QUOTES].to_numpy(float)
        where=rights.ticker==ticker
        source=rights.loc[where,FIELDS]
        dates=pd.DatetimeIndex(source.den)
        require(dates.equals(WEEKDAYS),"all opportunities")
        proof,ids=zip(*paper(ticker,group.reset_index(drop=True),dates,other))
        pd.testing.assert_frame_equal(pd.DataFrame(proof,columns=FIELDS),source.reset_index(drop=True),
                                      check_exact=True,check_dtype=False)
        pd.testing.assert_frame_equal(pd.DataFrame(ids,columns=PREFIX),prefix.loc[where].reset_index(drop=True),
                                      check_exact=True)
        openings=times.get_indexer(dates+76*STEP)
        waits=times.get_indexer(dates+75*STEP)
        for r,indices,at,wait in zip(source.itertuples(),ids,openings,waits):
            if r.Q:
                op=values[at,0] if at>=0 else None
                close=values[wait,3] if wait>=0 else None
                item=increments(r,values[list(indices[1:])],op,close)
            else:
                item=dict(source_id=r.source_id,slot15=wait>=0,available=at>=0)
            for j,start in enumerate((6,10),1):
                ids=indices[start+1:start+5]
                if -1 not in ids:
                    box=values[list(ids)]
                    high=max(box[:,1])
                    touches=box[box[:,1]==high]
                    item[f"high{j}_flat"]=sum(touches[:,2]==high)
                    item[f"high{j}_only_flat"]=int(all(touches[:,2]==high))
            rows.append(item)
    result=pd.DataFrame(rows,columns=OUT)
    require(result.source_id.equals(rights.source_id),"trace alignment")
    for col in OUT[3:]:
        result[col]=result[col].astype(float)
    return result
