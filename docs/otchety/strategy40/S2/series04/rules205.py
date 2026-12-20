"""Only today's observable mark, yesterday's completed amounts, or cash at start."""
from decimal import Decimal
import numpy as np
from book import cents,charge,price
from .longbook import GROUPS,PAIRS
from .rules204 import rules as previous,active,detail,checks as check,FILES as PRIOR

FILES=(*PRIOR,'rules204.py')
MATCH=False


def last_positive(rows,d):
    for date in range(d-1,-1,-1):
        m=(rows['day']<=date)&(rows['day']+rows['sell']//54>=date)
        if not m.any():
            return True
        money=0
        for r in rows[m]:
            h=date-r['day']
            money+=r['future_net'][h-1] if h else r['net']-r['next_net']
        if money:
            return money>0
    return True


def adjust(p,k,d,j,history):
    if k=='D':
        return 1.
    cfg=p.scenario
    r=history[history['q']>0]
    if k=='C':
        return float(last_positive(r,d))
    if k=='B':
        closed=r['day']+r['sell']//54<d
        r0=r[~closed]
        spent=sum(sum(charge(int(t['q']),price(t['o'],cfg.bp))) for t in r0)
        return float(17*cfg.reserve+r['net'][closed].sum()-spent>=cfg.reserve)
    net=0
    for t in active(r,d):
        name=t['j']
        values=p.close[:p.first+d+1,name].ravel()[:-8]
        last=values[np.flatnonzero(np.isfinite(values))[-1]]
        net+=cents(Decimal(str(last))*int(t['q']))-sum(charge(int(t['q']),price(t['o'],cfg.bp)))
    return .5 if net<0 else 1.


def rules(p):
    result=previous(p)
    p.adjust=adjust
    return result


def checks(k,s):
    t=s['base']['arms']
    return dict(**check(k,s),average=t[k]['drawdown_pct']<t['D']['drawdown_pct'])
