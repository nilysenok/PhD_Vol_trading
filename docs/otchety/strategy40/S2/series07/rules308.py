"""One irrevocable choice of evening or morning per initial event."""
import numpy as np
from decimal import Decimal
from series04.rules179 import signal,FILES as OLD
from series02.daily import lag
from .orders import source,coverage,FILES as PRIOR,VARIABLE
from .across import move,parts,compare,ordered,crosses

FILES=(*PRIOR,*OLD,'../series04/rules179.py')
MATCH=False
GROUPS=[tuple('ABCDTUV')]
PAIRS=[(k,'V',0.) for k in 'ABC']


def decision(p,active,h,n):
    e=p.close[:,:,45]
    y=lag(e)
    market=p.market[:,45,3,None]
    prior=lag(market)
    valid=np.isfinite(e+y+prior+market)
    bad=valid&(e<y)&(e*prior<y*market)
    for i,j in zip(*np.where(active&valid&(e<y)&np.isclose(e*prior,y*market))):
        x,z,a,b=[Decimal(str(v)) for v in (e[i,j],y[i,j],prior[i,0],market[i,0])]
        bad[i,j]=x*a<z*b
    confirm=np.zeros_like(n)
    confirm[:-1]=p.close[1:,:,1]<p.close[1:,:,0]
    times=dict(A=np.where(n,46,2),B=np.where(bad,2,46),C=2,D=h,T=h,U=46,V=2)
    return times,dict(A=~n,B=bad,C=1,V=1),dict(A=np.isfinite(e+y),B=valid,C=confirm)


def rules(p):
    src,h=source(p)
    return move(p,src,*decision(p,src.signal,h,signal(p)[2]))


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    u,v=ordered(b['U']),ordered(b['V'])
    for k in 'ABCV':
        x=ordered(b[k])
        yes=x['q']>0
        extra[k].update(evening=compare(p,x,u,cfg),to_morning=crosses(p,x,v),
                        nights_taken=(yes&(x['trigger_day']==x['day'])).sum(),
                        waited=(yes&(x['trigger_day']<x['day'])).sum())
        if k=='C':
            assert np.array_equal(x[yes],v[yes])
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(other=min(z['evening']['scaled'])>0,
                net=min(np.subtract(t['arms'][k]['halves'],t['arms']['U']['halves']))>0,
                relative=min(z['scaled' if k=='C' else 'equal'])>0,
                price=k=='C' or min(z['quote'])>0)


def power(k,s):
    z=s['extra'][k]
    return (coverage(s,'DTUV') and min(z['paired'])>=20 and min(z['evening']['changes'])>=10
            and min(z['extra_right' if k=='C' else 'shifted'])>=10)
