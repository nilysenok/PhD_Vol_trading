"""Forward placebo nights with date reservations made before the first purchase."""
from dataclasses import replace
import numpy as np
from series02.daily import lag
from .night import starts,info,scaled,normal as checks
from .rules161 import recovery,FILES as HISTORY
from .rules139 import PAIRS,GROUPS
FILES=(*HISTORY,'rules161.py')


def schedule(e,regular):
    reservations=np.zeros_like(e)
    dates=np.flatnonzero(e.any(1))
    agenda=[]
    for index,i in enumerate(dates):
        if not regular and index<5:
            continue
        h=5 if regular else int(np.ceil(np.median(np.diff(dates[index-5:index]))))
        t=i+h
        if t>=len(e)-1:
            continue
        for j in np.flatnonzero(e[i]):
            if not reservations[t-1:t+2,j].any():
                reservations[t,j]=True
                agenda.append((i,j,t))
    return agenda


def rules(p):
    u=recovery(p)
    p.hold=np.ones_like(u.signal)
    p.plans={}
    r={}
    for k,d in GROUPS[:2]:
        x,y=np.zeros_like(u.signal),np.zeros_like(u.signal)
        p.plans[k]=schedule(u.signal,k=='A')
        for i,j,t in p.plans[k]:
            x[i,j]=y[t,j]=True
        r[k]=replace(u,signal=x,accept=x)
        r[d]=replace(u,signal=y,accept=y)
    v=np.log(u.reference/p.market[:,45,3,None])
    low=(u.scale>0)&(u.shock<-2.5*u.scale)&(v<=lag(v))
    due=starts(p,lag(low)==1)
    r['C']=replace(u,signal=due,accept=due&u.signal)
    r['U']=replace(u,signal=due,accept=due)
    return r


def detail2(p,b,arr,cfg):
    extra={}
    for k,d in GROUPS[:2]:
        y={(v['day']+p.first,v['j']):v for v in b[d]}
        w=np.array([y[t,j] for i,j,t in p.plans[k]],dtype=b[k].dtype)
        x=b[k]
        amount=np.minimum(w['debit'],x['debit'])
        v=amount*(x['net']/x['debit'].clip(min=1)-w['net']/w['debit'].clip(min=1))
        m=[x['day']<p.split,x['day']>=p.split]
        extra[k]=dict(**info(p,x),counts=[(amount[a]>0).sum() for a in m],
                      equal=[v[a].sum()/100 for a in m],shift=np.median(w['day']-x['day']))
    x,y=b['C'],b['U']
    f=x['q']>0
    assert np.array_equal(x[f],y[f])
    extra['C']=dict(**info(p,x),equal=scaled(x,y,p.split),removed=y['net'][~f].sum()/100)
    return extra


def power(k,s):
    return k=='C' or min(s['extra'][k]['counts'])>=20
