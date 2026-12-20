"""Only a completed 17:20 bar can cancel the long deadline."""
import numpy as np
from .rules282 import (common,detail as summary,checks,power,VARIABLE,PAIRS,GROUPS,FILES as OLD)
FILES=(*OLD,'rules282.py')


def reached(p,key,i,j,t):
    start=p.entries[key][i,j]-3
    target=p.open[i,j,start]
    close=p.close[t,j,45]
    if key=='A':
        return close>=target
    if key=='B':
        others=np.arange(17)!=j
        old=p.open[i,others,start]
        before=(p.close[i,others,start+2]/old).mean()
        now=(p.close[t,others,45]/old).mean()
        return p.close[i,j,start+2]/target<before and close/target>=now
    if key=='C':
        peak=start+p.volume[i,j,start:start+3].argmax()
        return close>p.close[i,j,peak]
    return False


def early(p,key,i,j,o,q,cfg):
    p.quick=46
    return reached(p,key,i,j,i)


def execute(p,key,i,j,o,q,paid,cfg,limit):
    if key=='D' or reached(p,key,i,j,i):
        return limit
    for night in range(1,4):
        if reached(p,key,i,j,i+night):
            return 54*night+46
    return limit


def rules(p):
    p.early,p.execute=early,execute
    return common(p)


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    ref=b['D']
    for k,x in b.items():
        delta=x['net']-ref['net']
        change=(x['q']>0)&(x['sell']!=ref['sell'])
        flows=[delta[change&(x['sell']//54==h)].sum() for h in range(4)]
        assert sum(flows)==delta.sum()
        extra[k].update(by_exit=np.array(flows)/100)
    return extra
