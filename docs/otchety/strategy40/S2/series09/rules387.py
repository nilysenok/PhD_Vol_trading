"""One bar of evidence. Make the order only after observing it, with no second chance."""
import numpy as np
from .corridor import choose,departure,install,regular,preparation
from .select import split,early
from .rules385 import GROUPS,PAIRS,VARIABLE,MATCH,FILES as ORIGINAL,checks,power as coverage,detail as summary
from .rules384 import timing

FILES=(*ORIGINAL,'rules384.py','rules385.py')


def rules(p):
    h=choose(p,dict(U=departure))['U']
    out=install(p,dict(dict.fromkeys('ABCTU',h),W=regular(p)),early)
    l,m,r,c=p.band['U']
    i,j=np.where(out['U'].signal)
    t=h[i,j]
    last=p.close[i,j,t]
    prior=np.minimum.reduce([p.low[i,j,t-k] for k in (3,2,1)])
    tests=dict(A=(last>c[i,j])&(last<m[i,j]),B=(p.low[i,j,t]<prior)&(last>=c[i,j]),
               C=p.high[i,j,t]<l[i,j],T=np.isfinite(last))
    for k,cond in tests.items():
        p.entries[k][i,j]+=1
        out[k].accept[i,j]=cond&np.isfinite(last)
        out[k].shock[i,j]=last-m[i,j]
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['initial']=0 if k=='W' else h[p.first+a['day'],a['j']]
    p.prepare=prepare
    return out


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k in 'ABCT':
        extra[k]['instant']=split(p,b[k],b['U'])
        extra[k]['timing']=timing(p,b[k],b['U'],cfg)
    return extra


def power(k,s):
    return coverage(k,s) and min(s['extra'][k]['instant'][:,1,0])>=20
