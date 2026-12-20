"""One prior fifty-session band for both the original and regular purchases."""
from dataclasses import replace
import numpy as np
from series03.rules153 import regimes
from series07.rules333 import changes
from . import horizon
from .horizon import FILES as OLD,VARIABLE,PAIRS,trade,coverage

FILES=(*OLD,'../series07/rules333.py')
GROUPS=[*horizon.GROUPS,('W',)]


def choose(p,k,i,j,t,o,q,cost,cfg):
    if k=='W':
        return 440
    h=i+4
    if t>=0 or not p.known[h,j]:
        return 224
    if p.top[h,j]:
        return 440 if k=='A' else 224
    if k=='B':
        return next((a*54+8 for a in range(5,8) if p.top[i+a,j]),440)
    y=p.close[:,:,45]
    others=np.delete(y[i+3]/y[i]-1,j)
    values=others[np.isfinite(others)]
    return 440 if k=='C' and len(values)>=12 and np.median(values)>0 else 224


def add(p,r):
    p.known,tests=regimes(p.close[:,:,45])
    p.top=p.known&tests[0]
    i,j=np.indices(p.top.shape)
    m=p.top&((i-p.first+j*7)%12==0)&(i>=p.first)&(i+8<len(i))
    blank=np.full_like(m,np.nan,float)
    p.entries['W']=np.where(m,25,2)
    r['W']=replace(r['T'],signal=m,accept=m&np.isfinite(p.close[:,:,24]),
                   reference=blank,shock=blank,scale=blank)
    return r


def rules(p):
    return add(p,horizon.run(p,choose))


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    for k in 'ABC':
        z[k]['ordinary']=changes(p,b[k],b['W'],cfg)
    return z


def checks(k,s):
    t=s['base']['extra']
    return dict(**horizon.condition_checks(k,s),ordinary=min(t[k]['ordinary']['scaled'])>0)


def power(k,s):
    return horizon.condition_power(k,s) and coverage(s,'W')
