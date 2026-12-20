"""Filter a common morning book before the purchase slot."""
from dataclasses import replace
import numpy as np
from series04.rules180 import scale,normalized
from series04.longbook import GROUPS,PAIRS
from .rules218 import morning,FILES as PRIOR

FILES=(*PRIOR,'rules218.py','../series04/rules180.py')
MATCH=False


def masks(g,f,prev):
    return f<g,(g<prev)&(f>=g),(f>g)&(f>prev)


def filtered(d,m):
    return dict(D=d,**{k:replace(d,accept=d.signal&v) for k,v in zip('ABC',m)})


def rules(p):
    d=morning(p)
    return filtered(d,masks(p.close[:,:,0],p.close[:,:,1],d.reference))


def compare(p,b,arr,cfg):
    extra={}
    d=b['D']
    joint=(b['B']['q']>0)&(b['C']['q']>0)
    for k in 'ABC':
        x=b[k]
        retained=x['q']>0
        assert np.array_equal(x[retained],d[retained])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      complement=normalized(scale(p,x),scale(p,d[~retained])),
                      omitted=d['net'][~retained].sum()/100,
                      joint=joint.sum(),overlap=d['net'][joint].sum()/100)
    return extra


detail=compare


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,opposite=k!='A' or min(t['complement'])>0)
