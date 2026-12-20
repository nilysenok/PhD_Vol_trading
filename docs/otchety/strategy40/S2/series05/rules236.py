"""Broad morning rally measured without the order's stock."""
from dataclasses import replace
import numpy as np
from .rules219 import filtered,compare,scale,normalized,GROUPS,PAIRS,MATCH
from .rules224 import regimes,lag,morning,FILES as PRIOR

FILES=(*PRIOR,'rules224.py','rules219.py')


def breadth(available,up,minimum):
    def rest(x):
        return x.sum(1,keepdims=True)-x
    n=rest(available)
    return n>=minimum,2*rest(available&up)>n


def rules(p):
    n=morning(p)
    g,f,o=p.close[:,:,0],p.close[:,:,1],p.open[:,:,1]
    m=p.market[:,1,0,None]
    r=p.market[:,1,3,None]
    ok,h=regimes(p.close[:,:,45])
    low=lag(ok&h[2])==1
    v=np.isfinite(f+o)
    full,b=breadth(v,f>o,12)
    enough,c=breadth(v&low,f>o,2)
    e=n.signal&(f<g)&(f<o)&full&np.isfinite(m+r)
    return filtered(replace(n,signal=e,accept=e),(r>m,b,c&enough))


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    for k in 'ABC':
        r=b['D'][(b['D']['q']>0)&(b[k]['q']==0)]
        i=r['day']+p.first
        valid=np.isfinite(p.market[i,r['buy'],0]+p.market[i+4,r['sell']%54,0])
        extra[k].update(excluded=[(valid&u).sum() for u in (r['day']<p.split,r['day']>=p.split)],
                        commonA=((b['A']['q']>0)&(b[k]['q']>0)).sum())
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,excluded=min(t['complement'])>0)


def power(k,s):
    return min(s['extra'][k]['excluded'])>=10
