"""Compare past capacity before both sides, the local floor, and waiting."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from .longbook import block,order,GROUPS,PAIRS
from .rules179 import signal,FILES as PRIOR
from .rules180 import scale,normalized
from .rules184 import compare,FILES as MORE
FILES=(*PRIOR,'rules179.py',*MORE,'rules184.py')
MATCH=False


def postpone(e,ok):
    f=np.zeros_like(e)
    a=np.zeros_like(e)
    due=np.full(e.shape,278)
    for t,j in zip(*np.where(e)):
        dates=np.flatnonzero(ok[t:t+3,j])
        delay=int(dates[0]) if len(dates) else 2
        f[t+delay,j]=True
        a[t+delay,j]=bool(len(dates))
        due[t+delay,j]-=54*delay
    return f,a,due


def rules(p):
    z,s,u=signal(p)
    e=block(p,u,5)
    d=order(p,z,s,e,278)
    v={k:cap(p,k)/10 for k in (45,46,47,7,8,9)}
    weight=np.nan_to_num(np.min(list(v.values()),axis=0)/v[46])
    full=v[46]>=1e7/M
    f,a,due=postpone(e,full)
    return dict(D=d,A=replace(d,accept=e&full&(v[8]>=1e7/M)),
                B=replace(d,accept=e&(weight>0),weight=weight),
                C=replace(d,signal=f,accept=a,anchor=due))


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)))
    x,y=b['C'],b['D']
    extra['C'].update(compare(p,x,y))
    i=x[np.lexsort((x['day'],x['j']))]
    j=y[np.lexsort((y['day'],y['j']))]
    late=(i['q']>0)&(i['day']>j['day'])
    extra['C'].update(waited=[(late&m).sum() for m in (j['day']<p.split,j['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']
    cost=lambda x:t['arms'][x]['over_buy']+t['arms'][x]['over_sell']
    return dict(scaled=min(t['extra'][k]['comparison'])>0,pressure=cost(k)<cost('D'))


def power(k,s):
    return k!='C' or min(s['extra'][k]['waited'])>=10
