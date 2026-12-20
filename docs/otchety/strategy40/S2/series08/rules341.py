"""Compare the original half-hour opening to known morning closes four days later."""
import numpy as np
from . import horizon
from .horizon import FILES,VARIABLE,GROUPS,trade,conditional,condition_checks as checks,condition_power as power,CONDITIONAL as PAIRS


@conditional
def choose(p,k,i,j,o,q,cost,cfg):
    prior=p.open[i,j,int(p.entries[k][i,j])-3]
    g,f=p.close[i+4,j,:2]
    selected=dict(A=f<prior,B=f>=prior,C=f<prior and f>g)
    return 440 if selected[k] else 224


def rules(p):
    return horizon.run(p,choose)


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    t=b['T']
    seen=np.isfinite(p.close[p.first+t['day']+4,t['j'],1])
    eligible=(t['q']>0)&(t['nday']<0)
    z['T']['no_f']=(eligible&~seen).sum()
    assert not ((b['A']['net']+b['B']['net']!=t['net']+b['U']['net'])&eligible&seen).any()
    return z
