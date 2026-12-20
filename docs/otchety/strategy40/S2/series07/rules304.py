"""Only closed prices and prior traded quantities enter the three conditions."""
from decimal import Decimal
import numpy as np
from .orders import source,install,parts,compare,coverage,VARIABLE
from .rules302 import checks as basic,power,MATCH,PAIRS,GROUPS,FILES as OLD
FILES=(*OLD,'rules302.py')


def conditions(p,i,j,h):
    y=p.close[i,j,h:46]
    v=p.volume[i,j,h:46]
    if not (np.isfinite(y+v).all() and (v>0).all()):
        return None
    r=p.close[i,j,h-1]
    a=sum(Decimal(str(z)) for z in y)<Decimal(str(r))*len(y)
    b=v[y<r].sum()*2>v.sum()
    c=y[-1]<r and y[-1]==y.min() and 2*np.count_nonzero(y>y[-1])>len(y)
    return a,b,c


def rules(p):
    src,h=source(p)
    mask={k:np.zeros_like(src.signal) for k in 'ABC'}
    p.incomplete=0
    for i,j in zip(*np.where(src.signal)):
        allowed=conditions(p,i,j,h[i,j])
        if allowed is None:
            p.incomplete+=1
            continue
        for k,r in zip('ABC',allowed):
            mask[k][i,j]=r
    return install(p,src,dict(A=46,B=46,C=46,D=h,T=h,U=46),mask)


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    for k in 'ABC':
        x,y=b[k],b['U']
        yes=x['q']>0
        assert np.array_equal(x[yes],y[yes])
        short=b['T']['buy']-cfg.delay>=40
        masks=[yes&short,yes&~short]
        extra[k].update(original=compare(p,x,b['T'],cfg),comparison=extra[k]['scaled'],
                        incomplete=p.incomplete,length=[m.sum() for m in masks],
                        length_net=[x['net'][m].sum()/100 for m in masks])
    return extra


def checks(k,s):
    return dict(**basic(k,s),concentration=min(s['base']['extra'][k]['cut'])>0)
