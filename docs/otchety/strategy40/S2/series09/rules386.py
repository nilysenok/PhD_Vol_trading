"""One fixed allocation price. Vary only the admissibility and the guard."""
from decimal import Decimal as D, localcontext
import numpy as np
from book import price
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,checks,power,detail as describe,rules_for
from .corridor import departure,submit


def ratio(s):
    return D(10000-s)*1999/(D(10000+s)*2001)


def conditions(low,mid,c):
    with localcontext() as ctx:
        ctx.prec=55
        guard=D(str(c))*D('1.005')
        return guard<D(str(low))*ratio(2),guard<D(str(mid))*ratio(12)**2


def post(p,key,i,j,k,budget,lot,cfg,row):
    if key!='B':
        return submit(p,key,i,j,k,budget,lot,cfg,row)
    t=int(p.entries[key][i,j])
    assert k==t+cfg.delay
    g=D(str(p.close[i,j,t-1]))*D('1.005')
    with localcontext() as ctx:
        ctx.prec=55
        limit=min(g,D(str(row['floor']))*ratio(2))
    q=int(budget//(price(g,cfg.bp)*lot))*lot
    row['posted'],row['guard']=q,float(limit)
    if not q:
        row['status']='sub_lot'
        return None
    if not p.present[i,j,k]:
        row['status']='no_open'
        return None
    o=p.open[i,j,k]
    if D(str(o))>limit:
        row['status']='guard'
        return None
    return o,price(o,cfg.bp),q


def rules(p):
    out=rules_for(p,dict.fromkeys('ABCT',departure))
    l,m,_,end=p.band['T']
    for i,j in zip(*np.where(out['T'].signal)):
        out['A'].accept[i,j],out['C'].accept[i,j]=conditions(l[i,j],m[i,j],end[i,j])
    p.submit=post
    return out


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    ref=b['T']
    for k in 'ABC':
        x=b[k]
        for field in ('day','j','buy','release'):
            assert np.array_equal(x[field],ref[field])
        missed=(x['q']==0)&(ref['q']>0)
        extra[k]['lost']={h:[np.sum(missed&(x['status']==h)),
                             ref['net'][missed&(x['status']==h)].sum()/100]
                          for h in np.unique(x['status'][missed])}
    return extra
