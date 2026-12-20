"""Only after a decision can movement since the auction be measured."""
import numpy as np
from .rules276 import (filter_first,conditions,peers,detail as summary,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,OTHERS,FILES as OLD)
FILES=(*OLD,'rules276.py')


def levels(y,e,t,h):
    g=y[0]
    x=y[1:h]
    end=y[h+2]
    a=g>e and x.min()>=e>end
    b=g<e and g<x.max()<e and end<g
    c=(g<e and end<y[:h+2].min() and t[0]<1 and t[h+2]<=1 and
       (np.diff(t[h-1:h+3])>0).all())
    return a,b,c


def rules(p):
    z,s,_,cases=conditions(p)
    e=np.roll(p.close[:,:,45],1,0)
    rel=peers(p.close/e[:,:,None])
    present=np.isfinite(e+p.close[:,:,0])&np.isin(np.arange(z.shape[1]),list(OTHERS))
    d=cases[0]&present[:,:,None]
    tests=np.zeros((3,*d.shape),bool)
    for i,j,t in zip(*np.where(d)):
        tests[:,i,j,t]=levels(p.close[i,j],e[i,j],rel[i,j],SLOTS[t])
    return filter_first(p,z,s,d,tests)


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    assert not ((b['A']['q']>0)&((b['B']['q']>0)|(b['C']['q']>0))).any()
    for k,x in b.items():
        rows=x[x['q']>0]
        g=p.close[rows['day']+p.first,rows['j'],0]
        earlier=(rows['o']-g)*rows['q']
        parts=(rows['day']<p.split,rows['day']>=p.split)
        overlap=(x['q']>0)&(b['C']['q']>0)
        extra[k].update(before=[earlier[h].sum() for h in parts],
                        earned=[rows['net'][h].sum()/100 for h in parts],
                        overlap_c=overlap.sum(),amount_c=x['net'][overlap].sum()/100)
    return extra
