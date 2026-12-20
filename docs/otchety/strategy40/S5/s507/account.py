"""Per-campaign charges, computed from the recorded positions on the unmodified calendar."""
from collections import defaultdict
from math import fsum

import numpy as np
import pandas as pd

from candidate.numbers import near
from capital05_money import WEIGHT
from r05_adapter import TRADE,PAPERS,require
from s504.prefix import split
from s507.limits import Day,Load,Amount,charges


def accounts(tables):
    days=tables['dni']
    days=days[days.den>=TRADE]
    dates=pd.DatetimeIndex(sorted(days.den.unique()))
    calendar=tables['rate'].set_index('date').rate.reindex(dates)
    dt=np.r_[1,np.diff(dates.values).astype('timedelta64[D]').astype(int)]
    rates=(calendar*dt/365).to_dict()
    tradable=days.set_index(['ticker','den'])
    requests={(o.ticker,o.entry):o for o in tables['requests'].itertuples() if pd.notna(o.entry)}
    trades={(t.ticker,t.vhod):t for t in tables['trades'].itertuples()}
    require(len(trades)==len(requests)==len(tables['trades']) and
            trades.keys()==requests.keys(),'fills')
    due=defaultdict(list)
    result={}
    for p,frame in tables['positions'].groupby('ticker',sort=False):
        axis=pd.DatetimeIndex(frame.vremya)
        starts=np.flatnonzero(np.diff(frame.position.to_numpy(),prepend=0.)>0)
        if not len(starts):
            continue
        di,first,counts=np.unique(frame.den.to_numpy(),return_index=True,return_counts=True)
        parts=np.repeat(np.arange(len(di)),counts)
        pos=split(frame)
        claims=defaultdict(dict)
        for i in starts:
            key=p,axis[i]
            event=requests[key]
            t=trades[key]
            sale=not pd.isna(t.vyhod)
            end=axis.get_loc(t.vyhod) if sale else len(frame)
            require(t.ves==WEIGHT and i<end<=len(frame) and (pos[i:end,0]==WEIGHT).all() and
                    (not sale or pos[end,0]==0),'campaign scope')
            through=end+int(sale)
            for k in range(parts[i],parts[through-1]+1):
                begin=first[k]
                n=min(end,begin+counts[k])-max(i,begin)
                identity=(event.night,t.vhod)
                require(identity not in claims[k] and n>=0,'campaign day')
                claims[k][identity]=Load(int(i<begin),int(n))
            q=pos[i:through]
            gross=fsum((q[:,2]+q[:,3])+q[:,4])
            fee=fsum(q[:,5])
            near(gross-fee,t.rezultat)
            result[key]=(gross,fee)
        for k,items in claims.items():
            stamp=pd.Timestamp(di[k])
            day=Day(int(counts[k]),float(rates[stamp]))
            amounts,cost,delta=charges(day,items,{v for v in items if not v[0]})
            near(cost,tradable.at[(p,stamp),'eksp']*day.rate)
            near(delta,fsum(x for (night,t),x in amounts.items() if not night))
            for (_,t),v in amounts.items():
                due[p,t].append(v)
    require(set(result)==set(due)==set(trades),'missing financial keys')
    near(fsum(fsum(v) for v in due.values()),fsum(days.eksp*days.den.map(rates)))
    near(fsum(v[1] for v in result.values()),fsum(days.komissiya))
    return {k:Amount(v[0],v[1],fsum(due[k])) for k,v in result.items()}
