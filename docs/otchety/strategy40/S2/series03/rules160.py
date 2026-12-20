"""Half-fund entries submitted on successive bars."""
from dataclasses import replace
import numpy as np
from book import execute
from series02.legs import fund
from .night import books,info
from .rules159 import signal,FILES as HISTORY,GROUPS,PAIRS
FILES=(*HISTORY,'rules159.py','../series02/legs.py')


def rules(p):
    z,s,e=signal(p)
    return {k:replace(row,budget='legs') for k,row in books(p,z,s,e,[e]*3).items()}


def trade(p,r,cfg):
    t=46+cfg.delay
    c,o=p.close[:,:,t],p.open[:,:,t]
    tests=dict(A=np.ones_like(c,bool),B=c<o,C=(c>o)&(c>=p.close[:,:,45]))
    def assemble(money):
        u=replace(r['D'],budget='past')
        x=execute(p,u,cfg,money//2,True)
        legs={k:[x] for k in r}
        filled=np.zeros_like(u.signal)
        filled[p.first+x['day'],x['j']]=x['q']>0
        for k,m in tests.items():
            v=replace(u,accept=filled&m,entry=47)
            legs[k].append(execute(p,v,cfg,money//2,True))
        return legs
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=p.legs[k]
        assert np.array_equal(x,b['D'])
        assert np.array_equal(y['net'],b[k]['net']-x['net'])
        mask=[x['day']<p.split,x['day']>=p.split]
        w=np.minimum(x['debit'],y['debit'])
        v=w*(y['net']/y['debit'].clip(min=1)-x['net']/x['debit'].clip(min=1))
        extra[k]=dict(**info(p,b[k]),pairs=[(w[g]>0).sum() for g in mask],
                      extra=[y['net'][g].sum()/100 for g in mask],equal=[v[g].sum()/100 for g in mask])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(add=min(t['extra'])>0,equal=min(t['equal'])>0)


def power(k,s):
    return min(s['extra'][k]['pairs'])>=20
