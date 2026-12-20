"""Lead and lag within the same equal-initial-value industry portfolio."""
import numpy as np
from dataclasses import replace
from .rules219 import filtered,compare,normalized,GROUPS,PAIRS,MATCH
from .rules232 import SETS,SECTOR,lag,morning,FILES as PRIOR

FILES=(*PRIOR,'rules232.py','rules219.py')


def peers(values):
    out=np.full_like(values,np.nan)
    for group in SETS:
        for j in group:
            out[:,j]=values[:,[h for h in group if h!=j]].mean(1)
    return out


def rules(p):
    n=morning(p)
    start=lag(n.reference)
    x,y,z=n.reference/start,p.close[:,:,0]/start,p.close[:,:,1]/start
    s,t,u=[peers(v) for v in (x,y,z)]
    e=n.signal&(z<y)&(z<u)&np.isfinite(s+t+u)
    return filtered(replace(n,signal=e,accept=e),(s<x,(x<s)&(u<t),u>=np.minimum(s,t)))


def proxy(p,x):
    r=x[x['q']>0]
    values=np.zeros((2,2))
    counts=np.zeros(2,dtype=int)
    for v in r:
        j,i=v['j'],v['day']+p.first
        names=[h for h in SETS[SECTOR[j]] if h!=j]
        end,bar=divmod(int(v['sell']),54)
        ratio=p.open[i+end,names,bar]/p.open[i,names,v['buy']]
        if np.isfinite(ratio).all():
            h=int(v['day']>=p.split)
            values[h]+=np.array([v['net']-(ratio.mean()-1)*v['debit'],v['debit']])/100
            counts[h]+=1
    return values,counts


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    ref=proxy(p,b['D'])[0]
    for k,x in b.items():
        a,count=proxy(p,x)
        extra.setdefault(k,{}).update(peers=a[:,0],tracked=count,sector=normalized(a,ref))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,peers=min(t['peers'])>0,sector=min(t['sector'])>0)


def power(k,s):
    for h in (k,'D'):
        v=s['extra'][h]
        if min(v['tracked'])<20 or sum(v['tracked'])<.95*v['count']:
            return False
    return True
