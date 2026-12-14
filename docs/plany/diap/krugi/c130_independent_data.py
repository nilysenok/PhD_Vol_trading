"""Independent observed-window arrays and scalar binary64 aggregates."""
import math
import numpy as np
import pandas as pd
from c114_independent_source import ready_levels,require


def finite(value):
    require(math.isfinite(value),'Nonfinite C130 reduction');return value


def mass(c,idx):
    v=finite(math.fsum(float(c['volume'][i]) for i in idx))
    z=None if v==0 else finite(math.fsum(float(c['p'][i])*float(c['volume'][i]) for i in idx)/v)
    return [int(len(idx)),v,z]


def prepare(contexts):
    output={}
    for t,ctx in sorted(contexts.items()):
        b=ctx['standard'];times=pd.DatetimeIndex(b.vremya);dates=times.normalize();ready=ready_levels(ctx,'S5')[0]
        spans={};full={};c={k:b[k].to_numpy() for k in ('bar','high','low','close','open','volume','Wstd')}
        c['p']=((c['high']+c['low'])+c['close'])/3.
        starts=np.r_[0,np.flatnonzero(dates.asi8[1:]!=dates.asi8[:-1])+1] if len(b) else np.array([],dtype=int)
        ends=np.r_[starts[1:],len(b)]
        for left,right in zip(starts,ends):
            d=dates[left];idx=np.arange(left,right);spans[d]=idx
            full[d]=finite(((float(max(c['high'][idx]))+float(min(c['low'][idx])))+float(c['close'][idx[-1]]))/3.)
        output[t]=dict(times=times,at={s:i for i,s in enumerate(times)},cols=c,spans=spans,full=full,dates=list(spans),ready=ready,q0={pd.Timestamp(d):float(r.Q0) for d,r in zip(ctx['days'].index,ctx['days'].itertuples())})
    return output


def window(z,day,minute,need_ready=True):
    end=day+pd.Timedelta(minutes=minute);i=z['at'].get(end-pd.Timedelta(minutes=10));c=z['cols']
    if i is None or c['volume'][i]<=0 or (need_ready and not z['ready'][int(c['bar'][i])]):return None
    idx=z['spans'][day];idx=idx[(z['times'][idx]>=day+pd.Timedelta(hours=10))&(z['times'][idx]+pd.Timedelta(minutes=10)<=end)]
    require(np.isfinite(c['p'][idx]).all(),'Nonfinite C130 typical')
    return dict(i=i,idx=idx,c=float(c['close'][i]),w=float(c['Wstd'][i]),q=finite(math.fsum(float(c['volume'][j]) for j in idx)))


def above(z,w,pivot):
    c=z['cols'];idx=w['idx'];selected=idx[(c['volume'][idx]>0)&(c['p'][idx]>pivot)];_,u,price=mass(c,selected)
    return [u,price,w['q']]


def day_rows(data,minute):
    out={}
    for t,z in data.items():
        for d in z['dates']:
            w=window(z,d,minute)
            if w is None:continue
            c=z['cols'];idx=w['idx'];positive=c['volume'][idx]>0
            w['up']=mass(c,idx[positive&(c['close'][idx]>c['open'][idx])]);w['down']=mass(c,idx[positive&(c['close'][idx]<c['open'][idx])])
            w['share']=finite(math.fsum(float(c['volume'][j]) for j in idx if c['p'][j]>w['w'])/w['q'])
            out.setdefault(d,{})[t]=w
    return out
