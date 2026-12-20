"""Compare observed three-day turnover to a strictly pre-entry baseline."""
import numpy as np
from . import horizon
from .horizon import VARIABLE,GROUPS,trade,conditional,condition_power as power,CONDITIONAL as PAIRS


from series07.rules305 import OTHERS
from k12dev import past
FILES=(*horizon.FILES,'../rules81.py','../series07/rules305.py','../series04/verify_path.py')


def amounts(p):
    ok=p.present[:,:,1:53]
    v=np.where(ok,p.low[:,:,1:53]*p.volume[:,:,1:53],0.).sum(2)
    v[ok.sum(2)<40]=np.nan
    p.cash=v
    p.initial=past(v,20,40)


@conditional
def choose(p,k,i,j,o,q,cost,cfg):
    if not hasattr(p,'cash'):
        amounts(p)
    v=p.cash[i+1:i+4]
    r=v.mean(0)/p.initial[i]
    if k=='B':
        peers=OTHERS.get(j,[])
        good=r[j]>1 and peers and np.median(r[peers])<=1
    elif k=='C':
        good=r[j]>=1 and v[0,j]<v[1,j]<v[2,j]
    else:
        good=r[j]<1
    return 440 if good else 224


def rules(p):
    return horizon.run(p,choose)


detail=horizon.detail


def checks(k,s):
    return dict(**horizon.condition_checks(k,s),
                capacity=all(min(s[h]['extra'][k]['profit'])>0 for h in ('half','m50','m100')))
