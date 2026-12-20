"""Only after a fill can the loss relative to its actual price be observed."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .longbook import GROUPS,PAIRS
from .rules179 import rules as extended,FILES as PRIOR
from .rules193 import detail as breakdown
FILES=(*PRIOR,'rules179.py','rules193.py','../rules81.py')


def response(p,k,t,j,opening,q,pay,cfg,limit):
    if k=='D' or limit!=278:
        return limit
    y=p.close[:,:,45]
    v=np.log(y[t:t+5,j]/p.market[t:t+5,45,3])
    others=next(([NAMES.index(h) for h in g.split() if h!=NAMES[j]]
                 for g in SECTORS if NAMES[j] in g.split()),[])
    for h in range(1,5):
        e=y[t+h,j]
        if k=='A':
            exit_now=e<opening and np.isfinite(v[0]) and v[h]<np.nanmin(v[:h])
        elif k=='B':
            exit_now=h>=2 and e<opening and y[t+h-1,j]<opening
        elif others:
            m=np.mean(np.log(y[t+h,others]/y[t,others]))
            exit_now=m>0 and np.log(e/y[t,j])-m<=np.log(y[t,j]/y[t-1,j])
        else:
            exit_now=False
        if exit_now:
            return 54*h+46
    return limit


def base(p,method):
    d=extended(p)['B']
    p.execute=method
    return {k:replace(d) for k in 'ABCD'}


def rules(p):
    return base(p,response)


def detail(p,b,arr,cfg):
    extra=breakdown(p,b,arr,cfg)
    d=b['D']
    for k in 'ABC':
        x=b[k]
        rising=(x['sell']<d['sell'])&(d['x']>x['x'])
        extra[k].update(recoveries=rising.sum(),forgone=(d['net']-x['net'])[rising].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['arms']
    return dict(risk=all(t[k][v]<t['D'][v] for v in ('drawdown_pct','portfolio_dd_pct')))
