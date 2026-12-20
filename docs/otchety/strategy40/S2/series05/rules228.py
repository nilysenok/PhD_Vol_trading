"""Path of the preceding rise using only completed observations."""
from decimal import Decimal
import numpy as np
from .rules224 import GROUPS,PAIRS,MATCH,past_window,build,detail
from .rules225 import checks,FILES as PRIOR

FILES=(*PRIOR,'rules225.py')


def rank(score,r,valid):
    count=valid.sum(1,keepdims=True)
    order=np.lexsort((-r,-score,~valid),axis=1)
    depth=np.argsort(order,axis=1)
    return valid&(count>=13)&(depth<(count+2)//3)&(r>1)


def longest(w):
    highs=w==np.maximum.accumulate(w,axis=2)
    t=np.arange(w.shape[2])
    return np.max(t-np.maximum.accumulate(np.where(highs,t,0),axis=2),axis=2)


def above(y):
    w=past_window(y,20)
    mean=w.mean(2)
    up=y>mean
    for i,j in zip(*np.where(np.isclose(y,mean,rtol=1.e-12,atol=0))):
        up[i,j]=20*Decimal(str(y[i,j]))>sum(Decimal(str(v)) for v in w[i,j])
    return past_window(up.astype(float),60).sum(2)


def rules(p):
    y=p.close[:,:,45]
    w=past_window(y,80)
    i=past_window(p.market[:,45,3,None],61)
    valid=np.isfinite(w).all(2)&np.isfinite(i).all(2)
    t=w[:,:,-61:]
    r=t[:,:,-1]/t[:,:,0]
    weeks=t[:,:,5::5]/t[:,:,:-1:5]>i[:,:,5::5]/i[:,:,:-1:5]
    scores=[weeks.sum(2),above(y),-longest(t),r]
    return build(p,[rank(u,r,valid) for u in scores])
