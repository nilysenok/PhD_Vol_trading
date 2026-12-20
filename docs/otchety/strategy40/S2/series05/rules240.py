"""One order on the open after the first observed recovery, no retries."""
from dataclasses import replace
import numpy as np
from series04.rules180 import scale,normalized
from .rules239 import morning,PAIRS,relative,FILES as PRIOR

FILES=(*PRIOR,'rules239.py','at_open.py')
GROUPS=[tuple('ABCD')]
VARIABLE=True


def decide(close,opening,index,idx_open,prev):
    g,f=close[:2]
    response=f/opening<=index[1]/idx_open
    rebound=False
    a=b=c=0
    for t in range(2,8):
        if not np.isfinite(close[t]):
            break
        v=close[t]
        if not a and g<=v<prev:
            a=t+1
        response=response and np.isfinite(index[t])
        if response and not b and v/opening>index[t]/idx_open:
            b=t+1
        if rebound and not c and v<close[t-1] and v<=f:
            c=t+1
        rebound|=v>close[t-1]
    return a,b,c


def rules(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    d=replace(n,signal=e,accept=e)
    p.entries={k:np.full(e.shape,2,dtype=int) for k in 'ABCD'}
    for i,j in zip(*np.where(e)):
        starts=decide(p.close[i,j],p.open[i,j,1],p.market[i,:,3],p.market[i,1,0],n.reference[i,j])
        for k,t in zip('ABC',starts):
            if t:
                p.entries[k][i,j]=t
    return dict(D=d,**{k:replace(d,accept=e&(p.entries[k]>2)) for k in 'ABC'})


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        bought=x['buy'][x['q']>0]
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),
                      entries=[(bought==h+cfg.delay).sum() for h in range(3,9)],
                      **relative(p,x,y,cfg))
    return extra


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0)
