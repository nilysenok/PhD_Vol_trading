"""One panel of orders per clock. Rank before opening and without substitution."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES,M,cap
from rules81 import SECTORS
from book import FIELDS
from series04.longbook import EXTRA,fill
from series07.at_open import mixed
from .corridor import VARIABLE,coverage,choose,departure,install,regular,preparation
from .select import early,changes,FILES as BASE
from .rules378 import GROUPS,PAIRS

FILES=(*BASE,'rules378.py','verify_capacity.py','test_capacity.py','../rules81.py')
SECTOR={NAMES.index(n):{NAMES.index(m) for m in g.split()} for g in SECTORS for n in g.split()}


def rules(p):
    h=choose(p,dict(T=departure))['T']
    out=install(p,dict(dict.fromkeys('ABCT',h),W=regular(p)),early)
    p.extra_fields.extend([('effective','f8'),('occupied','i4'),('cohort','i2'),('leader','i2')])
    return out


def trade(p,rules,cfg,groups):
    p.scenario,p.adjust=cfg,True
    keys=groups[0]
    days,js=np.nonzero(rules['T'].signal[p.first:])
    books={k:np.zeros(len(days),dtype=FIELDS+EXTRA+p.extra_fields) for k in keys}
    owners={k:{} for k in keys}
    wallet={k:[cfg.reserve]*M for k in keys}
    weight=np.ones_like(rules['T'].signal,float)
    h=p.entries['T']
    for pos in np.lexsort((js,h[p.first+days,js],days)):
        d,j=int(days[pos]),int(js[pos])
        i=p.first+d
        t=int(h[i,j])
        peers=set(np.flatnonzero(h[i]==t))
        industry=SECTOR.get(j,{j})
        leader=min(peers&industry,key=lambda n:(p.close[i,n,t-1]/p.band['T'][1][i,n],n))
        for k in keys:
            for name,a in list(owners[k].items()):
                if int(a['day'])+int(a['sell'])//54<d:
                    wallet[k][name]+=int(a['net'])
                    del owners[k][name]
        cash=min(cfg.reserve,*(a[j] for a in wallet.values()))
        for k in keys:
            active=set()
            for name,z in owners[k].items():
                ago=(d-int(z['day']))*54+t
                if z['buy']<ago<=z['sell']:
                    active.add(name)
            a=books[k][pos]
            a['day'],a['j']=d,j
            a['cohort'],a['leader']=len(peers),leader
            a['occupied']=sum(1<<int(n) for n in active)
            a['effective']=dict(A=j==leader,B=1/len(peers),C=not active&industry,T=1)[k]
            preparation(p,k,a,cfg,None)
            assert j not in owners[k]
            fill(p,a,replace(rules[k],entry=t),cfg,cash,cap(p,t+cfg.delay,cfg.upper),weight,k)
            if a['q']:
                owners[k][j]=a
                a['route']='market'
    del p.adjust
    books.update(mixed(p,dict(W=rules['W']),cfg,[('W',)]))
    books['W']['effective']=1.
    return books


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['T']
        assert np.all(x['q']<=y['q'])
        change=x['q']!=y['q']
        z=extra[k]=dict(changes=[(change&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        candidates=(x['effective']<1).sum(),empty=((x['effective']<1)&(y['q']==0)).sum())
        for ref in 'TW':
            z[ref]=changes(p,x,b[ref],cfg)
        z['comparison']=z['T']['scaled']
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    x,y=[s['base']['arms'][h] for h in (k,'T')]
    return dict(risk=x['drawdown_pct']<y['drawdown_pct'] and x['annual_pct']>=y['annual_pct'],
                scaled=min(*t['comparison'],*t['W']['scaled'])>0)


def power(k,s):
    return coverage(s,'TW') and min(s['extra'][k]['changes'])>=10
