"""One fixed follow-up hour. Compare eligibility on separately funded books."""
import numpy as np
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,rules_for,checks,power
from .rules384 import detail
from .corridor import departure

FILES=(*BASE,'rules384.py','verify_impulse.py','test_impulse.py')


def full(p,h,v):
    return departure(p,h,v)&(h>=16)&p.present[:,:,1:7].all(2)


def first(p,h,v):
    return full(p,h,v)&(v[0]>p.close[:,:,1:7].max(2))


def second(p,h,v):
    return full(p,h,v)&(v[2]<p.close[:,:,1:7].min(2))


def third(p,h,v):
    ref=np.median(p.close[:,:,1:7],axis=2)
    return (full(p,h,v)&(v[0]>=ref)&(p.close[:,:,h-4]>p.close[:,:,h-9])
            &(v[3]>ref)&(v[4]<ref))


def rules(p):
    return rules_for(p,dict(A=first,B=second,C=third,T=departure))
