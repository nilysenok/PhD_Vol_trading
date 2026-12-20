"""An industry reference always excludes the stock itself."""
import numpy as np
from rules81 import SECTORS
from k12dev import NAMES
from series04.rules180 import normalized
from .rules267 import history
from .rules272 import (filter_first,conditions,detail as summary,checks as required,power as enough,
                       MATCH,VARIABLE,PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules272.py','../rules81.py','../series04/verify_path.py')
OTHERS={NAMES.index(n):[NAMES.index(h) for h in g.split() if h!=n]
        for g in SECTORS for n in g.split()}


def peers(x):
    out=np.full_like(x,np.nan)
    for j,g in OTHERS.items():
        out[:,j]=x[:,g].mean(1)
    return out


def middle(z):
    ordered=np.sort(z,axis=1)
    small=ordered[:,7:8]
    mid=ordered[:,8:9]
    big=ordered[:,9:10]
    return (np.where(z<mid,mid,small)+np.where(z>mid,mid,big))/2


def market(p):
    return np.log(p.market[:,SLOTS+2,3]/p.market[:,SLOTS,0])[:,None,:]


def rules(p):
    z,s,_,cases=conditions(p)
    i=market(p)
    m,sd=history(i)
    r=z-i
    u,v=history(r)
    sector=peers(z)
    d=cases[0]&(sd>0)&(abs(i-m)<=3*sd)&(v>0)&np.isfinite(sector)&np.isfinite(z).all(1,keepdims=True)
    return filter_first(p,z,s,d,((r<0)&(r<u-3*v),z<middle(z),(sector*i>0)&(z<sector)))


def industry(p,x):
    val=np.zeros((2,2))
    hits=np.zeros(2,int)
    for r in x[x['q']>0]:
        g=OTHERS[r['j']]
        t=int(r['day']>=p.split)
        h,u=divmod(r['sell'],54)
        i=r['day']+p.first
        ratio=p.open[i+h,g,u]/p.open[i,g,r['buy']]
        if np.isfinite(ratio).all():
            val[t]+=[r['net']-(ratio.mean()-1)*r['debit'],r['debit']]
            hits[t]+=1
    return val/100,hits


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    ref=industry(p,b['D'])[0]
    for k,x in b.items():
        pair,n=industry(p,x)
        extra[k].update(peers=pair[:,0],tracked=n,peer_debit=pair[:,1],sector=normalized(pair,ref))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**required(k,s),peers=min(t['peers'])>0,sector=min(t['sector'])>0)


def power(k,s):
    for h in (k,'D'):
        v=s['extra'][h]
        if min(v['tracked'])<20 or sum(v['tracked'])<.95*v['count']:
            return False
    return enough(k,s)
