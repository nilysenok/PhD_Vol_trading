"""Declining an eligible appointment consumes only that original event."""
import numpy as np
from .dynamic import (VARIABLE,FILES,MATCH,setup,trade,changes,coverage,detail as summary)

KEYS='ABCTUX'
GROUPS=[(k,) for k in KEYS]
PAIRS=[(k,'T',0.) for k in 'ABC']


def execute(p,k,i,j,o,q,cost,cfg,limit):
    return 224 if k=='X' or p.n[i:i+4,j].any() else 440


def release(k,a):
    d=int(a['day'])
    if k=='X':
        return d+4
    if not a['effective']:
        return d
    if k=='U' or not a['q']:
        return d+8
    return int(a['sold_at'])//54


def prepare(p,k,a,cfg,prior):
    d,j=int(a['day']),a['j']
    history=prior[prior['j']==j]
    paid=history[history['q']>0]
    a['last_buy']=-1
    a['effective']=1
    if not len(paid):
        return
    prev=int(paid[-1]['day'])
    a['last_buy']=prev
    assert paid[-1]['sold_at']<d*54
    for v in paid[:-3:-1]:
        if v['sell']//54!=8:
            break
        a['streak']+=1
    if k=='C':
        a['effective']=int(p.shock[d+p.first,j]<p.shock[prev+p.first,j])
    elif history[-1]['q'] and (k=='A' or k=='B' and a['streak']==2):
        a['effective']=0


def install(p,src):
    p.meta.extend([('effective','i1'),('last_buy','i4'),('streak','i1')])
    p.adjust,p.prepare,p.shock=True,prepare,src.shock


def rules(p):
    r=setup(p,execute,release,KEYS)
    install(p,r['X'])
    return r


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg,PAIRS)
    paid={(a['day'],a['j']):a['net'] for a in b['T'] if a['q']}
    for k in 'ABC':
        t=np.zeros((2,3),np.int64)
        for a in b[k][b[k]['effective']==0]:
            key=a['day'],a['j']
            t[int(a['day']>=p.split)]+=[1,int(key in paid),paid.get(key,0)]
        z[k].update(declined=t/[1,1,100],fixed=changes(p,b[k],b['U'],cfg))
    return z


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TUX') and min(t['paired'])>=20 and min(t['declined'][:,1])>=10


def checks(k,s):
    v=s['base']
    z=v['extra'][k]
    return dict(relative=min(z['comparison'])>0,frequent=min(z['frequent'])>0,
                commission=v['arms'][k]['fee']<v['arms']['T']['fee'])
