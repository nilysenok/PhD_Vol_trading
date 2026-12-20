"""Remove the recent week or require dispersed past gains."""
import numpy as np
from .rules224 import GROUPS,PAIRS,MATCH,leaders,past_window,build,detail
from .rules225 import checks,FILES as PRIOR

FILES=(*PRIOR,'rules225.py')


def prior(w):
    valid=np.isfinite(w).all(2)
    eligible=valid&(valid.sum(1,keepdims=True)>=13)
    u=np.log(w[:,:,-1]/w[:,:,0])
    earlier=np.log(w[:,:,-6]/w[:,:,0])
    week=(np.diff(w[:,:,::5],axis=2)>0).sum(2)
    peak=np.log(w[:,:,1:]/w[:,:,:-1]).max(2)
    d=leaders(u,valid)&(u>0)
    return leaders(earlier,valid)&(earlier>0),eligible&(u>0)&(week>=8),d&(2*peak<u),d


def rules(p):
    return build(p,prior(past_window(p.close[:,:,45],61)))
