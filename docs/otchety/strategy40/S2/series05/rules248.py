"""Only today's observed hour may cancel the four-night hold."""
import numpy as np
from .rules245 import GROUPS,PAIRS,full,detail as summary,checks as cash,power,FILES as PRIOR

FILES=(*PRIOR,'rules245.py')


def decision(p,key,i,j,o,q,cfg):
    start,end=p.close[i,j,[44,50]]
    if not np.isfinite(end) or key=='D':
        return False
    if key=='A':
        return end<o and end<start
    if key=='B':
        return start>o and p.market[i,50,3]<p.market[i,44,3]
    return end<p.low[i,j,1] or end>p.high[i,j,1]


def rules(p):
    p.early=decision
    return dict.fromkeys('ABCD',full(p))


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    d=b['D']
    for k in 'ABC':
        x=b[k]
        v=(arr[k]['net']-arr['D']['net']).sum(1)
        later=(x['next_net']-d['next_net']).sum()
        extra[k].update(today=(v.sum()-later)/100,later=later/100,
                        trim=(v.sum()-np.sort(v)[-3:].sum())/100)
    return extra


def checks(k,s):
    t=s['base']
    risk=all(t['arms'][k][v]<t['arms']['D'][v] for v in ('drawdown_pct','portfolio_dd_pct'))
    return dict(**cash(k,s),risk=risk,trim=t['extra'][k]['trim']>0)
