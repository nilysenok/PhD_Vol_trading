"""Yesterday at this clock is fixed before the current observation."""
import numpy as np
from .corridor import departure,choose,install,preparation,regular
from .select import PAIRS,VARIABLE,MATCH,FILES,early,changes,coverage,detail as describe
from .select import power as covered,checks as required

GROUPS=[(k,) for k in 'ABCTWU']


def prior(m):
    return np.concatenate([np.zeros_like(m[:1]),m[:-1]])


def familiar(p,h,v):
    yesterday=prior(v[1])
    return departure(p,h,v)&(yesterday>=v[0])&(yesterday<=v[2])


def repeated(p,h,v):
    back=(p.close[:,:,h:53]>=v[1][:,:,None]).any(2)
    return prior(departure(p,h,v)&back)&v[5]


def both(p,h,v):
    return repeated(p,h,v)&departure(p,h,v)


def close(p,h,v):
    return departure(p,h,v)&(100*v[4]<99*prior(p.close[:,:,53]))


def rules(p):
    hours=choose(p,dict(A=familiar,B=both,C=close,T=departure,U=repeated))
    out=install(p,dict(hours,W=regular(p)),early)
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['initial']=0 if k in 'WU' else hours['T'][p.first+a['day'],a['j']]
    p.prepare=prepare
    return out


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABC':
        t=extra[k]['U']=changes(p,b[k],b['U'],cfg)
        t['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr['U']['net'],[p.split])]
    return extra


def checks(k,s):
    t=s['base']['extra'][k]['U']
    return dict(required(k,s),yesterday=min(*t['cash'],*t['scaled'])>0)


def power(k,s):
    return covered(k,s) and coverage(s,'U')
