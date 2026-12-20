"""Known turnover and exit volume before the fourth-morning order."""
from decimal import Decimal
import numpy as np
from k12dev import past,cap
from book import price
from series07.orders import compare,submit
from .rules348 import (setup,source,block,evening,coverage,VARIABLE,pairs,bridge,FILES as OLD)

FILES=(*OLD,'rules348.py')
GROUPS=[tuple(g) for g in ('ABCL','TU','X')]
PAIRS=[(k,'L',0.) for k in 'ABC']


def ceiling(p,k,i,j,cfg,v):
    if k=='A':
        slot=int(p.entries['T'][i-4,j])+cfg.delay
        return np.minimum(v,cap(p,slot,cfg.upper)[i-4,j])
    if k=='C':
        both=np.minimum(v,cap(p,8,cfg.upper)[i,j])
        if not np.isfinite(both) or Decimal(str(both))*cfg.participation*Decimal('100.05')<(cfg.reserve-2)*100:
            return 0.
    return v


def place(p,k,i,j,t,budget,lot,cfg,row):
    if k!='B':
        return submit(p,k,i,j,t,budget,lot,cfg,row)
    assert t==8+cfg.delay
    history=p.volume8[i,j]
    limit=int(history*cfg.participation//(100*lot))*lot if np.isfinite(history) else 0
    guard=Decimal(str(p.close[i,j,7]))*Decimal('1.005')
    q=min(limit,int(budget//(price(guard,cfg.bp)*lot))*lot)
    row['exit_cap'],row['posted'],row['guard']=limit,q,float(guard)
    if not q:
        row['status']='sub_lot'
    elif not p.present[i,j,t]:
        row['status']='no_open'
    elif Decimal(str(p.open[i,j,t]))>guard:
        row['status']='guard'
    else:
        o=p.open[i,j,t]
        return o,price(o,cfg.bp),q


def install(p):
    p.extra_fields.append(('exit_cap','i8'))
    p.volume8=past(np.where(p.present[:,:,-1],p.volume[:,:,8],np.nan),20,40)
    p.ceiling,p.submit=ceiling,place


def rules(p):
    out=setup(p,*source(p),block(p,evening(p)[2],5),dict.fromkeys('ABCL',8),False)
    install(p)
    return out


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T'])}
    for k in 'ABC':
        x,y=b[k],b['L']
        assert np.all(x['q']<=y['q'])
        change=x['q']!=y['q']
        extra[k]=dict(**compare(p,x,y,cfg),bridge=bridge(p,x,b['U'],b['T'],cfg),
                      changes=[(m&change).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      saved=(y['debit']-x['debit']).sum()/100)
        assert not any(extra[k]['quote'])
    return extra


def checks(k,s):
    def better(name):
        x,y=[s[name]['arms'][r] for r in (k,'L')]
        return x['over_buy']+x['over_sell']<y['over_buy']+y['over_sell'] and x['annual_pct']>=y['annual_pct']
    return dict(capacity=all(better(h) for h in ('base','m50','m100')),
                normal=min(s['base']['extra'][k]['scaled'])>0)


def power(k,s):
    return coverage(s,'TUXL') and min(s['extra'][k]['changes'])>=10
