"""Count price shocks among the other names on a common time grid."""
import numpy as np
from .rules267 import moves
from .rules276 import (filter_first,conditions,history,detail as summary,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,market,OTHERS,FILES as OLD)
FILES=(*OLD,'rules276.py')


def others(flag):
    return flag.sum(1,keepdims=True)-flag


def breadth(z,w,strong,i,scale):
    shocks=others(strong)
    up=others(z>0)
    return (shocks==0)&(up>=9),(shocks>=1)&(abs(i)<=scale),(others(w<0)>=9)&(up>=9)


def rules(p):
    z,s,_,cases=conditions(p)
    w=moves(p,SLOTS-3)
    m,_=history(z)
    i=market(p)
    prior=np.log(p.market[:,SLOTS-1,3]/p.market[:,SLOTS-3,0])[:,None,:]
    _,scale=history(i)
    ok=np.isfinite(z+w)&(s>0)
    d=cases[0]&ok.all(1,keepdims=True)&np.isfinite(prior+i)&(scale>0)
    d&=np.isin(np.arange(z.shape[1]),list(OTHERS))[None,:,None]
    return filter_first(p,z,s,d,breadth(z,w,(z<0)&(z<m-3*s),i,scale))


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k,x in b.items():
        a=x[x['q']>0]
        days,n=np.unique(a['day'],return_counts=True)
        use=np.isin(a['day'],days[n>1])
        extra[k].update(crowded=(n>1).sum(),related=use.sum(),related_net=a['net'][use].sum()/100)
    return extra
