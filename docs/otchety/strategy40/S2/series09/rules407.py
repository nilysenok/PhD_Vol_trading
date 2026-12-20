"""One reserved block, amount determined before either market order."""
import numpy as np
from k12dev import cap
from .corridor import VARIABLE,coverage,choose,departure,install,regular
from .select import early,changes,FILES as BASE
from .rules378 import GROUPS,PAIRS

FILES=(*BASE,'rules378.py','verify_bid.py','test_bid.py','../series05/verify_orders.py')


def ceiling(p,k,i,j,cfg,v):
    if k in 'TW':
        return v
    h=int(p.entries[k][i,j])
    if k=='B':
        hist=slice(h-9,h-3)
        limit=np.median((p.high if cfg.upper else p.low)[i,j,hist]*p.volume[i,j,hist])
    else:
        limit=cap(p,h+cfg.delay+(3 if k=='A' else 6),cfg.upper)[i,j]
    return np.minimum(v,limit)


def rules(p):
    p.ceiling=ceiling
    h=choose(p,dict(T=departure))['T']
    return install(p,dict(dict.fromkeys('ABCT',h),W=regular(p)),early)


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['T']
        assert np.all(x['q']<=y['q'])
        change=x['q']!=y['q']
        for field in ('day','j','buy'):
            assert np.array_equal(x[field],y[field])
        for field in ('sell','x','o'):
            m=x['q']>0
            assert np.array_equal(x[field][m],y[field][m])
        t=extra[k]=dict(changes=[(change&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        saved=(y['debit']-x['debit']).sum()/100)
        for ref in 'TW':
            t[ref]=changes(p,x,b[ref],cfg)
        t['comparison']=t['T']['scaled']
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    def better(env):
        x,y=[s[env]['arms'][v] for v in (k,'T')]
        return x['over_buy']+x['over_sell']<y['over_buy']+y['over_sell'] and x['annual_pct']>=y['annual_pct']
    return dict(capacity=all(better(v) for v in ('base','m50','m100')),
                normal=min(*t['comparison'],*t['W']['scaled'])>0)


def power(k,s):
    return coverage(s,'TW') and min(s['extra'][k]['changes'])>=10
