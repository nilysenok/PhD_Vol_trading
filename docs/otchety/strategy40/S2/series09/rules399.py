"""One fixed follow-up hour. Compare eligibility on separately funded books."""
import numpy as np
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,rules_for,checks,power
from .rules384 import detail
from .corridor import departure
from decimal import Decimal

FILES=(*BASE,'rules384.py','verify_impulse.py','test_impulse.py')


def first(p,h,v):
    ok=departure(p,h,v)
    for i,j in zip(*np.where(ok)):
        prices=[Decimal(str(x)) for x in p.close[i,j,h-9:h-3]]
        changes=sorted({abs(a-b) for a,b in zip(prices,prices[1:]) if a!=b})
        distance=min(prices)-Decimal(str(v[4][i,j]))
        ok[i,j]=len(changes)>=2 and distance>=sum(changes[:2])
    return ok


def second(p,h,v):
    down=lambda a:a[:,:,h-1]<a[:,:,h-2]
    return departure(p,h,v)&down(p.close)&down(p.low)&down(p.high)


def third(p,h,v):
    vals=np.sort(p.close[:,:,h-9:h-3],axis=2)
    return departure(p,h,v)&(np.diff(vals,axis=2)>0).all(2)


def rules(p):
    return rules_for(p,dict(A=first,B=second,C=third,T=departure))
