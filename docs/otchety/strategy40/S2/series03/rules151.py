"""One member of a precommitted pair, with a common capacity ceiling."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .night import events,order,info,normal as checks
GROUPS=list(zip('ABC','DTU'))
PAIRS=[(k,d,0.) for k,d in GROUPS]


def choose(p,g,eligible,direction):
    left,right=[np.zeros_like(eligible) for _ in range(2)]
    for i in range(p.first,len(g)-1):
        keep=eligible[i]&~(left[i-1]|right[i-1])&(abs(direction[i])>0)
        ids=np.flatnonzero(keep)
        ids=ids[np.argsort(g[i,ids],kind='stable')]
        if len(ids)<2 or g[i,ids[0]]>=-2:
            continue
        same=ids[direction[i,ids]==direction[i,ids[0]]]
        if len(same)>=2:
            left[i,same[0]]=right[i,same[1]]=True
    return left,right


def rules(p):
    a,b,_=events(p)
    x,s,_=a
    r,t,_=b
    available=(x<0)&np.isfinite(x+r)&(s>0)&(t>0)
    sign=np.sign(p.close[:,:,45]-p.close[:,:,39])
    result={}
    for (k,d),(z,v,_) in zip(GROUPS,[a,b,a]):
        g=(z-past(z,60,120))/np.where(v>0,v,np.nan)
        l,h=choose(p,g,available,sign if k=='C' else np.ones_like(g))
        u=replace(order(p,z,v,l|h),exit='morning',anchor=np.zeros_like(z),budget='pool')
        result[k]=replace(u,accept=l)
        result[d]=replace(u,accept=h)
    return result


def detail2(p,b,arr,cfg):
    extra={}
    for k,d in GROUPS:
        x,y=[b[key][b[key]['status']!='filter'] for key in [k,d]]
        assert np.array_equal(x['day'],y['day']) and not (x['j']==y['j']).any()
        assert np.array_equal(x['limit'],y['limit'])
        w=np.minimum(x['debit'],y['debit'])
        v=w*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
        m=[x['day']<p.split,x['day']>=p.split]
        extra[k]=dict(**info(p,b[k]),equal=[v[g].sum()/100 for g in m],
                      pairs=[(w[g]>0).sum() for g in m],single=[(u['q'][w==0]>0).sum() for u in (x,y)],
                      other=[u['net'][w==0].sum()/100 for u in (x,y)])
    return extra


def power(k,s):
    return min(s['extra'][k]['pairs'])>=20
