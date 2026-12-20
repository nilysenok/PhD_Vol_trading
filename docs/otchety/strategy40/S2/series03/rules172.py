"""One recipient from the same sector at the same time."""
import numpy as np
from k12dev import NAMES,cap
from rules81 import SECTORS
from series02.daily import lag
from .night import starts,events,order,info,normal
from .rules139 import GROUPS,PAIRS
FILES=('rules139.py','../rules81.py')


def rank(x,y,volume):
    first=np.argsort(x,kind='stable')
    liquid=np.argsort(-volume,kind='stable')[:2]
    return [first[:2],first[np.isin(first,liquid)],np.argsort(y,kind='stable')[:2]]


def rules(p):
    x,s,e=events(p)[0]
    y=np.log(p.close[:,:,39]/lag(p.close[:,:,45]))
    amount=cap(p,46)
    p.hold=np.ones_like(e)
    sector=np.full(e.shape[1],-1)
    masks={k:np.zeros_like(e) for k in 'ABCDTU'}
    for g,group in enumerate(SECTORS):
        js=np.array(sorted(NAMES.index(h) for h in group.split()))
        sector[js]=g
        valid=np.isfinite(x[:,js]+y[:,js]+amount[:,js])&(amount[:,js]>0)
        due=valid.all(1)&e[:,js].any(1)
        for t in np.flatnonzero(starts(p,due)):
            for keys,ids in zip(GROUPS,rank(x[t,js],y[t,js],amount[t,js])):
                for k,j in zip(keys,js[ids]):
                    masks[k][t,j]=True
    p.sector=sector
    return {k:order(p,x,s,m) for k,m in masks.items()}


def detail2(p,b,arr,cfg):
    extra={}
    def sorted_rows(h):
        rows=b[h]
        i=np.lexsort((p.sector[rows['j']],rows['day']))
        return rows[i]
    for k,d in GROUPS:
        x,y=sorted_rows(k),sorted_rows(d)
        sector=p.sector[x['j']]
        assert np.array_equal(sector,p.sector[y['j']]) and np.array_equal(x['day'],y['day'])
        assert (x['j']!=y['j']).all()
        w=np.minimum(x['debit'],y['debit'])
        v=w*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
        m=[x['day']<p.split,x['day']>=p.split]
        extra[k]=dict(**info(p,x),counts=[(w[h]>0).sum() for h in m],
                      equal=[v[h].sum()/100 for h in m],changed=(x['j']!=sorted_rows('A')['j']).sum(),
                      sectors=[(x['net']-y['net'])[sector==i].sum()/100 for i in range(len(SECTORS))])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]['sectors']
    return dict(**normal(k,s),sector=sum(t)>max(t))


def power(k,s):
    return min(s['extra'][k]['counts'])>=20
