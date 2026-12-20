"""One night, a second after confirmation and the full four on initial weakness."""
import numpy as np
from .shorten import (filter_orders,detail as ordinary,fall,PAIRS,GROUPS,VARIABLE,FILES,pairs,
                      checks as required,power as ready)


def execute(p,key,i,j,o,q,paid,cfg,limit):
    if key=='A':
        return 62
    if key=='B':
        return 116 if p.close[i+1,j,1]<p.close[i+1,j,0] else 62
    if key=='C' and not p.close[i,j,50]<p.close[i-1,j,50]:
        return 62
    return limit


def rules(p):
    p.execute=execute
    return filter_orders(p,fall(p,49,51),{})


def recover(x):
    count=trades=0
    for r in x[x['sell']>x['due']]:
        nxt=x[(x['j']==r['j'])&(x['day']>r['day'])]
        if len(nxt):
            assert nxt[0]['day']>r['day']+4
            count+=1
            trades+=int(nxt[0]['q']>0)
    return [count,trades]


def detail(p,b,arr,cfg):
    extra=ordinary(p,b,arr,cfg)
    for k in 'ABCU':
        for name in ('day','j','buy','limit','posted','guard','q','o','status'):
            assert np.array_equal(b[k][name],b['U'][name])
        extra[k].update(next_order=recover(b[k]))
        if k in 'BC':
            extra[k]['extension']=pairs(p,b[k],b['A'])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**required(k,s),extension=k=='A' or min(t['extension']['profit'])>0)


def power(k,s):
    return ready(k,s) and (k=='A' or min(s['extra'][k]['extension']['changes'])>=10)
