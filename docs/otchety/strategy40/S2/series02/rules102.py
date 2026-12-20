"""Initial, renewed and first recovering observations within a run."""
import numpy as np
from book import Rule
from .daily import sources,lag,gap as detail2
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def episodes(ok,low,r):
    d=low&(lag(ok)==1)
    first=d&(lag(low)==0)
    renewed=first.copy()
    renewed[:10]=False
    renewed[10:]&=np.lib.stride_tricks.sliding_window_view(low[:-1],10,axis=0).any(2)
    renewed[10:]&=np.lib.stride_tricks.sliding_window_view(ok[:-1],10,axis=0).all(2)
    recovering=np.zeros_like(d)
    waiting=np.zeros(ok.shape[1],bool)
    for i in range(len(d)):
        recovering[i]=d[i]&waiting&(r[i]>0)
        waiting=(waiting|first[i])&d[i]&~recovering[i]
    return dict(A=first,B=renewed,C=recovering,D=d)


def rules(p):
    z=sources(p)
    mask=episodes(z['base'],z['base']&z['low'],z['r'])
    return {k:Rule(z['ref'],z['level'],z['sd'],mask['D'],v,np.full_like(z['ref'],np.inf),z['ref'],1,10)
            for k,v in mask.items()}
