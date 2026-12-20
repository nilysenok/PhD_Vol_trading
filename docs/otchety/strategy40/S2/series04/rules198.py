"""One decision on the eve of the first long break."""
from dataclasses import replace
import numpy as np
from book import charge,price
from .longbook import GROUPS,PAIRS
from .rules181 import major,lag
from .rules193 import rules as fixed,FILES as PRIOR

FILES=(*PRIOR,'rules193.py','rules181.py')


def leave(p,k,i,j,h,o,q,cfg):
    if k=='A':
        return True
    if k=='C':
        return not p.isolated[i,j]
    if k=='D':
        return False
    e=p.close[i+h,j,45 if h else 50]
    if not np.isfinite(e):
        return True
    d=i-p.first
    debit,fee=charge(q,price(o,cfg.bp))
    credit,exit_fee=charge(q,price(e,-cfg.bp))
    return credit-exit_fee-debit-fee<=debit*sum(p.rf[d+1:d+h+1])


def early(p,k,i,j,o,q,cfg):
    return p.long_break[i] and leave(p,k,i,j,0,o,q,cfg)


def execute(p,k,i,j,o,q,pay,cfg,limit):
    found=np.flatnonzero(p.long_break[i:i+5])
    if not len(found) or found[0]==0:
        return limit
    h=int(found[0])
    sale=54*h+46
    return sale if sale<limit and leave(p,k,i,j,h,o,q,cfg) else limit


def rules(p):
    d=fixed(p)['A']
    p.long_break=np.r_[np.diff(p.calendar.values).astype('timedelta64[D]').astype(int)>=3,False]
    y=p.close[:,:,45]
    p.isolated=major(np.log(y/lag(y)))
    p.early,p.execute=early,execute
    return {k:replace(d) for k in 'ABCD'}


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],d[field])
        m=x['sell']<d['sell']
        assert np.all(x['sell']<=d['sell'])
        gap=0.
        for r in d[m]:
            i,j=p.first+r['day'],r['j']
            t=i+np.flatnonzero(p.long_break[i:i+5])[0]
            prev=p.close[t,j,p.present[t,j]][-1]
            opening=p.open[t+1,j,p.present[t+1,j]][0]
            gap+=(opening-prev)*r['q']
        extra[k]=dict(exit0=(m&(x['sell']<54)).sum(),miss=x['early_miss'].sum(),skipped=gap,
                      changed=[(m&v).sum() for v in (x['day']<p.split,x['day']>=p.split)])
    return extra
