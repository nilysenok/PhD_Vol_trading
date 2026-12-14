"""One native array/three-clock slice and exact event-mass cache per input/strategy."""
from fractions import Fraction
import numpy as np
import pandas as pd
from c114_independent_source import ready_levels


def prepare(contexts):
    out={}
    for t,ctx in sorted(contexts.items()):
        b=ctx['standard'];times=pd.DatetimeIndex(b.vremya);days=times.normalize()
        starts=np.r_[0,np.flatnonzero(days[1:]!=days[:-1])+1] if len(b) else np.array([],dtype=int)
        dates=list(days[starts]);ends=np.r_[starts[1:],len(b)];slots={}
        cols={k:b[k].to_numpy() for k in ('bar','close','volume','Q0')}
        for day,left,right in zip(dates,starts,ends):
            idx=np.arange(left,right);minute=times[idx].hour*60+times[idx].minute
            good=(times[idx].asi8%600000000000==0)&np.isin(minute,[1050,1060,1070])
            row=np.full(3,-1,dtype=np.int64);row[((minute[good]-1050)//10).astype(int)]=idx[good];slots[day]=row
        out[t]=dict(cols=cols,dates=dates,slots=slots,raw_days=pd.DatetimeIndex(ctx['bars'].vremya).normalize().to_numpy(),
            ready={s:ready_levels(ctx,s)[0] for s in ('S5','S6')})
    return out


def daily(prepared,crossings):
    sums={t:{} for t in prepared}
    for r in crossings.itertuples():
        if not r.qualified:continue
        day=pd.Timestamp(prepared[r.ticker]['raw_days'][r.bar]);z=sums[r.ticker].setdefault(day,dict(A=Fraction(),n=0,plus=[],minus=[],last=0.))
        v=Fraction(float(r.weight));p=Fraction(float(r.typical));z['A']+=r.direction*v;z['n']+=1;z['last']=float(r.level)
        z['plus' if r.direction>0 else 'minus'].append((v,p))
    for values in sums.values():
        for z in values.values():
            for key in ('plus','minus'):
                terms=z[key];mass=sum((v for v,p in terms),Fraction())
                z[key]=None if mass==0 else sum((v*p for v,p in terms),Fraction())/mass
    return sums


def state(sums,t,day):return sums[t].get(day,dict(A=Fraction(),n=0,plus=None,minus=None,last=None))


def quote(data,day,strategy,offset=0):
    row=data['slots'].get(day);i=-1 if row is None else int(row[1+offset])
    if i<0 or data['cols']['volume'][i]<=0:return None
    if not data['ready'][strategy][data['cols']['bar'][i]]:return None
    return float(data['cols']['close'][i])
