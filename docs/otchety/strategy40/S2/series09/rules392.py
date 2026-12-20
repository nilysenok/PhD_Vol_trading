"""One fixed early close, a conditional early close and a conditional extension."""
import numpy as np
from .milestone import GROUPS,PAIRS,VARIABLE,FILES,setup,checks,power,detail as summary


def event(p,k,i,j,b,o,q,cfg,r):
    if k=='B' and p.close[i,j,44]>=r['floor']:
        return 44
    if k=='C' and p.close[i,j,50]>=r['center']:
        return 50
    return -1


def deadline(p,k,i,j,b,t,cfg):
    if k=='F' or (k=='C' and t==50):
        return 0
    if k=='A':
        return 44
    return 45 if t==44 else 51


def rules(p):
    return setup(p,event,fallback=deadline)


def bridge(p,x,y):
    remaining=x['next_net']-y['next_net']
    today=x['net']-y['net']-remaining
    changed=x['sell']!=y['sell']
    parts=[x['day']<p.split,x['day']>=p.split]
    return np.array([[(changed&m).sum(),today[m].sum(),remaining[m].sum(),
                       (m&x['early_miss']).sum()] for m in parts])/[1,100,100,1]


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k in 'ABCF':
        extra.setdefault(k,{})['bridge']=bridge(p,b[k],b['T'])
    return extra
