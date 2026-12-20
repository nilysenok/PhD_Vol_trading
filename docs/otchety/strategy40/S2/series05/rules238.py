"""Input liquidity only from completed bars, participation checked ex post."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from k12dev import past
from .rules219 import morning,filtered,compare,GROUPS,PAIRS,MATCH,FILES as PRIOR

FILES=(*PRIOR,'rules219.py')


def bottom(f,h,l):
    left=4*(f-l)
    right=h-l
    good=left<=right
    for i,j in zip(*np.where((h>l)&(abs(left-right)<1.e-12*l))):
        good[i,j]=4*Decimal(str(f[i,j]))<=3*Decimal(str(l[i,j]))+Decimal(str(h[i,j]))
    return good&(h>l)


def rules(p):
    n=morning(p)
    vol=p.low[:,:,:2]*p.volume[:,:,:2]
    first=np.where(vol[:,:,1]>0,vol[:,:,1],np.nan)
    r=first/np.where(vol[:,:,0]>0,vol[:,:,0],np.nan)
    g,f=p.close[:,:,0],p.close[:,:,1]
    h,l=p.high[:,:,1],p.low[:,:,1]
    w=np.log(h/l)
    v,m,s=[past(a,60,120) for a in (first,r,w)]
    e=n.signal&(f<g)&np.isfinite(v+m+s+r+w)
    a=first<v/2
    b=(first>v)&bottom(f,h,l)
    c=(r>2*m)&(w<=s)
    return filtered(replace(n,signal=e,accept=e),(a,b,c))


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    for k,x in b.items():
        ok=(x['q']>0)&(x['over_in']==0)&(x['over_out']==0)
        m=[ok&(x['day']<p.split),ok&(x['day']>=p.split)]
        extra.setdefault(k,{}).update(clean=[x['net'][u].sum()/100 for u in m],available=[u.sum() for u in m])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,capacity=min(t['clean'])>0,
                shifted=min(s['late']['extra'][k]['comparison'])>0)


def power(k,s):
    return min(s['extra'][k]['available'])>=20
