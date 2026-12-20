"""Only observations complete before the morning order, strict comparison at equality."""
from decimal import Decimal
from dataclasses import replace
import numpy as np
from .rules219 import GROUPS,PAIRS,MATCH,morning,scale,normalized,FILES as HISTORY

FILES=(*HISTORY,'rules219.py')


def below(f,row):
    return 6*Decimal(str(f))<sum(Decimal(str(a)) for a in row)


def rules(p):
    n=morning(p)
    g,f,o=p.close[:,:,0],p.close[:,:,1],p.open[:,:,1]
    prev=np.roll(p.close[:,:,48:54],1,0)
    e=n.signal&np.isfinite(g+f+o)&np.isfinite(prev).all(2)
    c=np.zeros_like(e)
    for i,j in zip(*np.where(e)):
        c[i,j]=below(f[i,j],prev[i,j])
    return {k:replace(n,signal=e,accept=e&a) for k,a in zip('ABCD',[f<prev[:,:,-1],f<o,c,f<g])}


def detail(p,b,arr,cfg):
    extra={}
    y=b['D']
    for k in 'ABC':
        x=b[k]
        yes,ref=x['q']>0,y['q']>0
        assert np.array_equal(x[yes&ref],y[yes&ref])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),
                      added=x['net'][~ref].sum()/100,missed=y['net'][~yes].sum()/100,
                      changes=[((yes!=ref)&a).sum() for a in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0)
