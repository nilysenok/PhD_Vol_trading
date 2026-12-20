"""Age relative to ten lagged weekly observations."""
import numpy as np
from series03.rules161 import recovery
from .longbook import order,block,GROUPS,PAIRS
from .rules180 import scale,normalized
from .rules181 import lag
FILES=('rules180.py','rules181.py','../series03/rules161.py','../series03/rules152.py','../series03/rules139.py')
MATCH=False


def phases(v):
    past=np.stack([lag(v,i) for i in range(5,51,5)])
    z,s=v-past.mean(0),past.std(0,ddof=1)
    w=np.stack([lag(z,h) for h in range(4,0,-1)]+[z])
    r=np.stack([lag(s,h) for h in range(4,0,-1)]+[s])
    low=w< -2*r
    d=low[-1]&((r>0)&np.isfinite(w)).all(0)
    return z,s,[d&~low[:4].any(0),d&(w<0).all(0),d&~low[3]&low[:3].any(0),d]


def rules(p):
    z,s,events=phases(np.log(p.close[:,:,45]/p.market[:,45,3,None]))
    p.h=recovery(p).signal[p.first:]
    return {k:order(p,z,s,block(p,e,5),278) for k,e in zip('ABCD',events)}


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k,x in b.items():
        a=x[x['q']>0]
        u,j=a['day'],a['j']
        common=p.h[u,j]
        same=arr['D']['debit'][u,j]>0
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),same=same.sum(),
                      h=common.sum(),outside_h=[a['net'][mask&~common].sum()/100
                                             for mask in (u<p.split,u>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,independent=min(t['outside_h'])>0)
