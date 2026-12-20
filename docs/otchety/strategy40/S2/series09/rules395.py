"""Idiosyncratic decline relative to the index and a leave-one-out panel."""
import numpy as np
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,rules_for,checks,power
from .rules384 import detail
from .corridor import departure

FILES=(*BASE,'rules384.py','verify_impulse.py','test_impulse.py')


def inside(p,h,v):
    y=p.market[:,h-9:h-3,3]
    x=p.market[:,h-1,3]
    return departure(p,h,v)&((x>=y.min(1))&(x<=y.max(1)))[:,None]


def rising(p,h,v):
    high=p.market[:,h-9:h-3,3].max(1)
    return departure(p,h,v)&(p.market[:,h-1,3]>high)[:,None]


def other(p,h,v):
    test=departure(p,h,v)
    i,j=np.where(test)
    rel=v[4]/v[0]
    panel=rel[i][np.arange(17)!=j[:,None]].reshape(-1,16)
    test[i,j]=np.median(panel,axis=1)>1
    return test


def rules(p):
    return rules_for(p,dict(A=inside,B=rising,C=other,T=departure))
