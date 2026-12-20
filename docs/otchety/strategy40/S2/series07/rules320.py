"""Observed recovery against an index and an industry excluding the buyer."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from series04.rules180 import normalized
from .filters import (filter_orders,detail as ordinary,fall,PAIRS,GROUPS,VARIABLE,MATCH,
                      common_checks,power as ready,FILES as OLD)
FILES=(*OLD,'filters.py','../rules81.py','../series04/verify_path.py')
OTHERS={NAMES.index(n):[NAMES.index(h) for h in g.split() if h!=n]
        for g in SECTORS for n in g.split()}


def calendar(p):
    u=fall(p,49,51)
    good=np.zeros_like(u)
    m=p.market[:,:,3]
    for j,g in OTHERS.items():
        ids=g+[j]
        valid=np.isfinite(p.close[:,ids,1:51]).all((1,2))
        good[:,j]=valid&np.isfinite(p.open[:,ids,49]).all(1)
    good&=np.isfinite(m[:,1:51]).all(1)[:,None]&np.isfinite(p.market[:,49,0,None])
    return u&good


def filters(p,u):
    y=p.close
    m=p.market[:,:,3]
    peak=m[:,1:48].max(1)
    a=(m[:,48]<peak)&(m[:,50]>=peak)
    b=(m[:,48]<m[:,45])&(m[:,50]>=m[:,45])
    c=np.zeros_like(u)
    for i,j in zip(*np.where(u)):
        g=OTHERS[j]
        change=(y[i,g,50]/p.open[i,g,49]).mean()
        group=(y[i,g,1:51]/y[i,g,1,None]).mean(0)
        rel=y[i,j,1:51]/y[i,j,1]/group
        c[i,j]=change>1 and rel[-1]<rel[:-1].min()
    return dict(A=u&a[:,None],B=u&b[:,None]&(y[:,:,48]<y[:,:,45])&(y[:,:,50]<y[:,:,45]),C=c)


def rules(p):
    u=calendar(p)
    return filter_orders(p,u,filters(p,u))


def sector(p,x):
    totals=np.zeros((2,2))
    n=np.zeros(2,int)
    for a in x[x['q']>0]:
        g=OTHERS[a['j']]
        t,j=int(a['day']>=p.split),a['day']+p.first
        d,h=divmod(int(a['sell']),54)
        ratio=(p.open[j+d,g,h]/p.open[j,g,a['buy']]).mean()
        if np.isfinite(ratio):
            n[t]+=1
            totals[t]+=[a['net']-(ratio-1)*a['debit'],a['debit']]
    return n,totals/100


def detail(p,b,arr,cfg):
    extra=ordinary(p,b,arr,cfg)
    for k in 'UABC':
        n,v=sector(p,b[k])
        extra[k].update(sector_n=n,sector=v[:,0],sector_debit=v[:,1])
        if k=='U':
            ref=v
        else:
            extra[k]['against']=normalized(v,ref)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**common_checks(k,s),sector=min(t['sector'])>0,vs_sector=min(t['against'])>0)


def power(k,s):
    def enough(x):
        t=s['extra'][x]
        return min(t['sector_n'])>=20 and sum(t['sector_n'])>=.95*t['count']
    return ready(k,s) and enough(k) and enough('U')
