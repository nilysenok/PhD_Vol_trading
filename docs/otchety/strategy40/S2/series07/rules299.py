"""One cap per trade from prior observations of every prescribed slot."""
import numpy as np
from k12dev import cap
from .orders import source,install,parts,compare,coverage,VARIABLE,FILES

GROUPS=[tuple('ABCDTUVW')]
PAIRS=list(zip('ABC','UVW',[0.]*3))


def ceiling(p,key,i,j,cfg,normal):
    if key not in 'ABC':
        return normal
    first=cap(p,int(p.entries['T'][i,j])+cfg.delay,cfg.upper)[i,j]
    if key=='C':
        first=np.minimum(first,cap(p,46+cfg.delay,cfg.upper)[i,j])
    return np.minimum(normal,first)


def rules(p):
    src,h=source(p)
    p.ceiling=ceiling
    return install(p,src,dict(A=h+6,B=46,C=51,D=h,T=h,U=h+6,V=46,W=51))


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    for k,d,_ in PAIRS:
        x,y=b[k],b[d]
        changed=x['q']<y['q']
        active=x['q']>0
        assert np.all(x['q']<=y['q'])
        assert np.array_equal(x['o'][active],y['o'][active])
        assert not any(extra[k]['quote'])
        extra[k].update(original=compare(p,x,b['T'],cfg),
                        changes=[(v&changed).sum() for v in (x['day']<p.split,x['day']>=p.split)],
                        debit_saved=(y['debit']-x['debit']).sum()/100,
                        loss=(y['net'][changed]-x['net'][changed]).sum()/100)
    return extra


def checks(k,s):
    d=dict(zip('ABC','UVW'))[k]
    def reduced(r):
        x,y=r['arms'][k],r['arms'][d]
        return x['over_buy']+x['over_sell']<y['over_buy']+y['over_sell'] and x['net']>=y['net']
    t=s['base']
    return dict(capacity=all(reduced(s[h]) for h in ('base','m50','m100')),
                immediate=min(np.subtract(t['arms'][k]['halves'],t['arms']['T']['halves']))>0,
                initial=min(t['extra'][k]['original']['scaled'])>0)


def power(k,s):
    return coverage(s,'DTUVW') and min(s['extra'][k]['changes'])>=10
