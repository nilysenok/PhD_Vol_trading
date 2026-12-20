"""One overnight, with the original half-hour fixed before any delay."""
import numpy as np
from k12dev import past
from .rules282 import (common,detail as summary,checks as required,power,
                       VARIABLE,PAIRS,GROUPS,FILES as OLD)
FILES=(*OLD,'rules282.py')


def execute(p,key,i,j,o,q,paid,cfg,limit):
    at=int(p.entries[key][i,j])
    if key=='A':
        return 54+at-3
    if key=='B' or (key=='C' and p.restored[i+1,j]):
        return 54+at
    return 62


def rules(p):
    v=(p.low[:,:,1:7]*p.volume[:,:,1:7]).sum(2)
    p.restored=v>=past(v,20,40)
    p.execute=execute
    return common(p)


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    x,y,c,d=[b[k] for k in 'ABCD']
    parts=(x['day']<p.split,x['day']>=p.split)
    extra['B']['increment']=[(y['net'][m]-x['net'][m]).sum()/100 for m in parts]
    pick=c['due']!=d['due']
    assert np.array_equal(c[pick],y[pick]) and np.array_equal(c[~pick],d[~pick])
    extra['C'].update(wait=pick.sum(),selected=c['net'][pick].sum()/100,
                      ordinary=c['net'][~pick].sum()/100)
    return extra


def checks(k,s):
    return dict(**required(k,s),increment=k!='B' or min(s['base']['extra'][k]['increment'])>0)
