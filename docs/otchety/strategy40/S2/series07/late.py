"""Late signals and the ordinary entry in the same slot."""
import numpy as np
from k12dev import past
from series05.rules230 import strongest
from .evening import create,detail_common,common_checks,coverage,VARIABLE,MATCH,FILES as PRIOR
from .orders import source,install,compare
from .rules315 import overlap,FILES as OLD

FILES=(*OLD,'rules315.py')
WINDOWS=((43,46),(46,49),(49,51))
PAIRS=list(zip('ABC','TUV',[0.]*3))
GROUPS=[tuple(g) for g in ('AT','BU','CV','XD')]


def fall(p,start,stop):
    r=np.log(p.close[:,:,stop-1]/p.open[:,:,start])
    r[~p.present[:,:,start:stop].all(2)]=np.nan
    mid=past(r,60,120)
    scale=past(r,60,120,True)
    return (r<0)&(scale>0)&(r<mid-3*scale)


def regular(p):
    d,j=np.indices(p.close.shape[:2])
    return (d-p.first+3*j)%26==0


def build(p,requests):
    signal,h=source(p)
    rules=install(p,signal,dict(X=h,D=h))
    entries=p.entries
    for slot,masks in requests.items():
        fresh=create(p,masks,slot)
        assert not fresh.keys()&rules.keys()
        entries.update(p.entries)
        rules.update(fresh)
    p.entries=entries
    return rules


def together(p,x,y,cfg):
    earlier={(t['day'],t['j']):i for i,t in enumerate(y) if t['q']}
    left,right=[],[]
    for i,r in enumerate(x):
        j=earlier.get((r['day'],r['j']))
        if r['q'] and j is not None:
            left.append(i)
            right.append(j)
    return compare(p,x[left],y[right],cfg)


def details(p,b,cfg,pairs=PAIRS):
    extra=detail_common(p,b,pairs)
    for k in 'ABC':
        extra[k].update(**overlap(p,b[k],b['X']),price=together(p,b[k],b['X'],cfg))
    return extra


def accept(k,s):
    return dict(**common_checks(k,s),separate=min(s['base']['extra'][k]['rest'])>0)


def enough(k,s):
    return coverage(s,'X'+'TUV'['ABC'.index(k)]) and min(s['extra'][k]['other'])>=20
