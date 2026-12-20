"""Audit saved observation times and exact path statistics. No order builder."""
import json
from fractions import Fraction as Q
import numpy as np
import pandas as pd
import binary_s605
import fractions_s605
from source_s605 import STEPS,QUOTES,require
from fields_s605 import WINDOWS


def verify(rights,prefix,positions,role):
    require(rights.source_id.is_unique and rights.source_id.equals(prefix.source_id),"trace IDs")
    solver={"author":binary_s605.solve,"independent":fractions_s605.solve}[role]
    proof=prefix.set_index("source_id")
    for ticker,block in positions.groupby("ticker"):
        t=pd.DatetimeIndex(block.vremya)
        rows=rights[rights.ticker==ticker]
        schedule=rows.den.to_numpy()[:,None]+np.arange(600,1070,10).astype("timedelta64[m]")[None,:]
        lookup=t.get_indexer(schedule.ravel()).reshape(len(rows),47)
        values=block[QUOTES].to_numpy(dtype=float)
        for slots,r in zip(lookup,rows.itertuples(index=False)):
            evidence=proof.loc[r.source_id]
            require(slots.tolist()==list(map(int,evidence.slots.split(","))) and slots[46]==r.bar
                    and r.source_id=="S605|"+ticker+"|"+r.den.strftime("%Y%m%d")
                    and r.at==r.den+pd.Timedelta(minutes=1070),"observation time")
            for i,c in zip((34,45,46),(r.C34,r.C45,r.C46)):
                j=slots[i]
                require((j<0 and pd.isna(c)) or (j>=0 and values[j,3]==c),"recorded price")
            tape=[(600+10*i,*values[j].tolist()) for i,j in enumerate(slots) if j>=0]
            x,missing,trail=solver(tape)
            require(json.loads(evidence.defects)==missing and json.loads(evidence.trace)==[list(v) for v in trail],
                    "observed trace")
            for k,v in x.items():
                ref=getattr(r,k)
                if k in STEPS:
                    v=max(-1,v)
                    expected=610+v*10 if v>=0 else -1
                    require(getattr(r,k+"_minute")==expected,"passage time")
                require((v is None and pd.isna(ref)) or v==ref,"trace field "+k)
            if r.ALL:
                require(len(trail)==13 and trail[6][2]==trail[0][3],"window continuity")
                drop=add=Q()
                for i,_,x,y,z in trail:
                    gap=abs(Q(x)-Q(y))
                    if i>34:
                        drop+=Q(z)-prior
                        add+=gap-Q(z)
                    prior=gap
                w=Q(r.U)-Q(r.F)
                require(drop==w*Q(r.drop) and add==w*Q(r.enter) and
                        add+drop==w*(Q(r.new)-Q(r.old)),"sum of shifts")


def defects(rights,prefix):
    require(rights.source_id.equals(prefix.source_id),"trace order")
    records=[]
    for r,p in zip(rights.itertuples(),prefix.itertuples()):
        missing,zero,first=json.loads(p.defects)
        require(len(first)==len(WINDOWS),"windows")
        for (window,(a,b)),observed in zip(WINDOWS.items(),first):
            x=next((k for k in missing if a<=k<=b),-1)
            y=next((k for k in zero if a<=k<=b),-1)
            require(observed==min((v for v in [x,y] if v>=0),default=-1),"first gap")
            records.append((r.part,window,x,y,observed,int(r.REF),int(r.fill_REF)))
    frame=pd.DataFrame(records,columns="part window missing zero first event purchase".split())
    return frame.groupby(["part","window","missing","zero","first"]).agg(
        n=("event","size"),ref=("event","sum"),bought=("purchase","sum")).reset_index()
