"""Reduce only a previously observable order amount. Do not release the stock."""
import numpy as np
from k12dev import past
from series04.rules178 import recovery
from series04.longbook import block
from .rules291 import GROUP
from .rules292 import sources,build,tag,coverage,MATCH,VARIABLE,PAIRS
from .rules295 import combine,FILES as OLD
from .rules267 import detail as history
FILES=(*OLD,'rules295.py','rules291.py','rules276.py','rules272.py','rules282.py',
       '../rules81.py','../series04/verify_path.py')
GROUPS=[tuple('ABCD')]


def weight(p,k,i,j,old):
    t=int(p.entries[k][i,j])
    if k=='A':
        low=p.weak[t][i]
        return .5 if low[j] and np.count_nonzero(low&(GROUP==GROUP[j]))>=2 else 1.
    if k=='B':
        other=(p.origin[k][i]!=0)&(p.entries[k][i]==t)&(GROUP==GROUP[j])
        return float(other.sum()==1)
    if k=='C' and t>=31:
        prior=old[(old['j']==j)&(old['buy']>=31+p.scenario.delay)][-5:]
        if len(prior)==5 and (prior['over_in']|prior['over_out']).sum()>=2:
            return .5
    return 1.


def prepare(p,k,row,cfg,earlier):
    tag(p,k,row,cfg,earlier)
    row['effective']=weight(p,k,row['day']+p.first,row['j'],earlier)


def rules(p):
    src=sources(p)
    h=recovery(p)
    src[3]=h,46
    c=combine(p,block(p,h.signal,1),src[2][0].signal)
    result=build(p,src,dict.fromkeys('ABCD',c),dict.fromkeys('ABCD',np.where(c==3,62,224)))
    p.weak={}
    for t in np.unique(p.entries['D'][c>0]):
        v=(p.low[:,:,t-3:t]*p.volume[:,:,t-3:t]).sum(2)
        p.weak[t]=v<past(v,60,120)
    p.training=True
    p.extra_fields.append(('effective','f8'))
    p.adjust,p.prepare=True,prepare
    return result


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    for k,x in b.items():
        valid=x['q']>0
        assert np.all(x['q']<=ref['q'])
        change=x['q']<ref['q']
        for field in ('buy','sell','o','x'):
            assert np.array_equal(x[field][valid],ref[field][valid])
        extra[k].update(counts=[(valid&(x['origin']==h)).sum() for h in range(1,5)],
                        pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,5)],
                        half=(x['effective']==.5).sum(),off=(x['effective']==0).sum(),
                        skipped=ref['net'][~valid].sum()/100,
                        size=(x['net'][valid]-ref['net'][valid]).sum()/100,
                        changes=[(m&change).sum() for m in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']
    a,d=t['arms'][k],t['arms']['D']
    def overload(h,l):
        v=s[h]['arms'][l]
        return v['over_buy']+v['over_sell']
    return dict(scaled=min(t['extra'][k]['comparison'])>0,
                pressure=all(overload(h,k)<overload(h,'D') for h in ('base','m50','m100')),
                risk=a['drawdown_pct']<d['drawdown_pct'] and a['annual_pct']>=d['annual_pct'])


def power(k,s):
    return coverage(s,'D') and min(s['extra'][k]['changes'])>=10
