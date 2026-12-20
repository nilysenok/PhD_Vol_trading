"""Budget before lot rounding. Old capacity and pressure are known before entry."""
import numpy as np
from k12dev import cap
from .rules213 import GROUPS,PAIRS,MATCH,rules as yearly,exposure,FILES as PRIOR

FILES=(*PRIOR,'rules213.py')


def first(e):
    m=np.full(e.shape,-1,int)
    for j in range(e.shape[1]):
        start=-20
        for i in np.flatnonzero(e[:,j]):
            if i>=start+20:
                start=i
            m[i,j]=start
    return m


def ceiling(p,k,i,j,cfg,normal):
    if k=='A':
        return np.min([normal,cap(p,2+cfg.delay,cfg.upper)[i,j],cap(p,8,cfg.upper)[i,j]])
    if k=='C':
        return np.minimum(normal,cap(p,46+cfg.delay,cfg.upper)[p.start[i,j],j])
    return normal


def choose(p,k,d,j,history):
    if k=='B':
        x=history[history['j']==j][-2:]
        if len(x)==2 and (x['over_in']|x['over_out']).all():
            return .5
    return 1.


def rules(p):
    r=yearly(p)
    p.start=first(r['D'].signal)
    p.adjust=choose
    p.ceiling=ceiling
    return r


def detail(p,b,arr,cfg):
    extra=exposure(p,b,arr,cfg)
    for k in 'ABC':
        changed=b[k]['q']!=b['D']['q']
        extra[k].update(different=[(changed&m).sum() for m in (b[k]['day']<p.split,b[k]['day']>=p.split)])
    return extra


def checks(k,s):
    def pressure(v):
        return v['over_buy']+v['over_sell']
    a,b,c=[s[t]['arms'] for t in ('base','m50','m100')]
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0,
                growth=a[k]['net']<b[k]['net']<c[k]['net'],
                size=all(x[k]['net']>x['D']['net'] and pressure(x[k])<pressure(x['D']) for x in (b,c)))


def power(k,s):
    return min(s['extra'][k]['different'])>=10
