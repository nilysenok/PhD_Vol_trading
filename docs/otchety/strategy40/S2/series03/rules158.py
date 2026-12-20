"""Weekday information for live decisions. Elapsed days for accounting only."""
from dataclasses import replace
import numpy as np
import pandas as pd
from .night import events,starts,books,info,normal as checks
from .rules153 import regimes
FILES=('rules153.py','rules152.py','rules139.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def dates(c):
    w=c.weekday.to_numpy()
    next_day=c+pd.to_timedelta(np.where(w==4,3,1),unit='D')
    end=(w<5)&(next_day.month.to_numpy()!=c.month.to_numpy())
    return (w<4)[:,None],np.where(w==4,1/3,1.)[:,None],~end[:,None]


def rules(p):
    z,s,u=events(p)[0]
    ok,m=regimes(p.close[:,:,45])
    e=starts(p,u)&ok&m[0]
    a,w,c=dates(p.calendar)
    r=books(p,z,s,e,[a,e,c])
    r['B']=replace(r['B'],weight=w)
    return r


def detail2(p,b,arr,cfg):
    extra={}
    calendar=np.diff(p.days.values.astype('datetime64[D]')).astype(int)
    for k in 'ABCD':
        h=b[k][b[k]['q']>0]
        d=h['day']
        pause=calendar[d]>1
        v=info(p,h)
        cash=h['net']-h['debit']*p.rf[d+1]
        assert abs(cash.sum()/100-v['with_claim']+v['claim']+v['interest'])<1e-6
        m=[d<p.split,d>=p.split]
        extra[k]=dict(**v,long_n=pause.sum(),long_net=h['net'][pause].sum()/100,
                      placed=[h['debit'][x].sum()/100 for x in m],rest=[cash[x].sum()/100 for x in m])
    y=extra['D']
    for k in 'ABC':
        x=extra[k]
        x['equal']=[min(a,b)*(c/max(a,1)-d/max(b,1)) for a,b,c,d in zip(
            x['placed'],y['placed'],x['rest'],y['rest'])]
    return extra
