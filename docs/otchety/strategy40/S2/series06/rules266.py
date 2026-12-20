"""One preselected day. Confirmation can only buy after a completed bar."""
from dataclasses import replace
import numpy as np
from book import charge,price
from .rules261 import (start,paused,detail as history,checks as required,power as enough,
                       MATCH,PAIRS,FILES as OLD)
from .rules258 import split

FILES=(*OLD,'rules261.py','at_open.py')
VARIABLE=True
GROUPS=[tuple('ABCDTU')]


def confirm(p,k,r,j):
    y=p.close[r,j]
    if k=='A':
        return 4 if y[3]<y[0] else 0
    if k=='B':
        return next((t+1 for t in range(2,8)
                     if y[t]>y[t-1] and y[t-1]==np.min(y[1:t])),0)
    market=p.market[r]
    return next((t+1 for t in range(2,8) if y[t]/market[t,3]>=y[0]/market[1,0]),0)


def rules(p):
    n,stop,down=start(p)
    d=paused(n,stop,lambda i,j,r:down[r,j])
    retry=d.signal&~n.signal
    out=dict(D=d,T=n,U=d)
    p.entries={k:np.full(n.signal.shape,2) for k in 'ABCDTU'}
    p.entries['U'][retry]=8
    for k in 'ABC':
        e=d.signal.copy()
        for i,j in zip(*np.where(retry)):
            t=confirm(p,k,i,j)
            if t:
                p.entries[k][i,j]=t
            else:
                e[i,j]=False
        out[k]=replace(d,accept=e)
    return out


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    d=b['D']
    for k in 'ABC':
        x=b[k]
        both=(x['q']>0)&(d['q']>0)&~p.initial[x['day']+p.first,x['j']]
        change=0
        for r,v in zip(x[both],d[both]):
            assert (r['sell'],r['x'])==(v['sell'],v['x'])
            q=min(int(r['q']),int(v['q']))
            change+=sum(charge(q,price(v['o'],cfg.bp)))-sum(charge(q,price(r['o'],cfg.bp)))
        net=x['net']-d['net']
        extra[k].update(vs_late=split(p,arr[k]['net']-arr['U']['net']),
                        matches=[(both&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        entry=change/100,size=(net[both].sum()-change)/100,lost=net[~both].sum()/100)
    return extra


def checks(k,s):
    return dict(**required(k,s),late_control=min(s['base']['extra'][k]['vs_late'])>0)


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['matches'])>=10
