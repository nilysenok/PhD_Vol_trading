"""Sale after one night, after recovery, or at the first new morning low."""
import numpy as np
from .rules348 import (setup,source,block,evening,coverage,VARIABLE,pairs,scale,normalized,FILES as OLD)

FILES=(*OLD,'rules348.py')
GROUPS=[tuple(g) for g in ('ABCL','W','TU','X')]
PAIRS=[(k,'L',0.) for k in 'ABC']


def exit_date(p,k,i,j,o,q,cost,cfg,limit):
    if k=='A':
        return 62
    if k not in 'BC':
        return limit
    start=8+cfg.delay
    history=p.close[i,j,start:]
    for t in range(1,4):
        g,f=p.close[i+t,j,:2]
        if k=='B' and f>=p.trigger_price[i-4,j]:
            return t*54+2
        if k=='C' and np.isfinite(g+f) and np.isfinite(history).any() and f<=min(g,np.nanmin(history)):
            return t*54+2
        history=np.r_[history,p.close[i+t,j]]
    return 224


def rules(p):
    src,h=source(p)
    p.trigger_price=src.reference
    p.execute=exit_date
    return setup(p,src,h,block(p,evening(p)[2],5),dict.fromkeys('ABCLW',8),False)


def savings(p,x,y):
    amt=np.zeros(2)
    for r,s in zip(x,y):
        if not r['q']:
            continue
        a=int(r['day'])
        first=a+int(r['sell'])//54
        end=a+int(s['sell'])//54
        amt[int(a>=p.split)]+=r['debit']*p.rf[first+1:end+1].sum()/100
    return amt


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T'])}
    for k in 'ABC':
        extra[k]=dict(**pairs(p,b[k],b['L']),savings=savings(p,b[k],b['L']),
                      ordinary=normalized(scale(p,b[k]),scale(p,b['W'])))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(cash=min(t['profit']+t['savings'])>0,ordinary=min(t['ordinary'])>0)


def power(k,s):
    return coverage(s,'TUXLW') and min(s['extra'][k]['changes'])>=10
