"""Observed gap decisions have no access to dividend timing."""
from dataclasses import replace
import numpy as np
from .longbook import block,order,PAIRS,GROUPS
from .rules180 import scale,normalized
from .rules181 import week,lag
from .rules184 import compare,FILES as PRIOR
FILES=(*PRIOR,'rules184.py')
MATCH=False


def deadline(p,e):
    due=np.full(e.shape,278)
    for i,j in zip(*np.where(e)):
        for t in range(i+1,i+6):
            close=p.close[t-1,j,p.present[t-1,j]][-1]
            if p.open[t,j,1]<=.98*close:
                due[i,j]=54*(t-i)+2
                break
    return due


def rules(p):
    z,s,u=week(p)[0]
    e=block(p,u,5)
    y=p.close[:,:,45]
    o=p.open[:,:,1]
    d=order(p,z,s,e,278)
    f=lag(e)==1
    return dict(D=d,A=replace(d,accept=e&~((o<=.98*lag(y))&(y>=o))),
                B=replace(d,anchor=deadline(p,e)),
                C=replace(order(p,lag(z),lag(s),f,224),accept=f&(y<lag(y))))


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        seen=[0,0]
        for r in x[x['q']>0]:
            t=p.first+r['day']
            if any((t+h,r['j']) in p.rights for h in range(1,1+r['sell']//54)):
                seen[int(r['day']>=p.split)]+=1
        extra[k]=dict(rights=seen)
    d=b['D']
    a=b['A']
    m=a['q']>0
    assert np.array_equal(a[m],d[m])
    extra['A'].update(comparison=normalized(scale(p,a),scale(p,d)),omitted=d['net'][~m].sum()/100)
    extra['C'].update(compare(p,b['C'],d,p.split))
    return extra


def checks(k,s):
    t=s['base']['extra']
    net=s['base']['arms']
    return dict(relative=min(t[k]['comparison' if k=='A' else 'equal'])>0,
                claims=net[k]['net']+t[k]['claims']>net['D']['net']+t['D']['claims'])


def power(k,s):
    return k=='A' or min(s['extra'][k]['paired'])>=20
