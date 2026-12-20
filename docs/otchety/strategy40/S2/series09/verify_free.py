"""Observe the inventory on the open left limit, separate from the order calendar."""
import numpy as np
from series07.verify_wait import protect,base
from .verify_prices import standard,assignment
from .verify_select import validate
from .verify_external import joined,overlap


def verify412(p,sig):
    raw=base(p)
    x=protect(p,sig,raw,'X',lambda k,i,j,h:(h,True),{})
    del p.proof
    entry=validate(p,sig,dict.fromkeys('ABCT',assignment(p,standard)))
    entry.update(x)
    def snapshot(b,cfg):
        sizes={}
        y=b['X']
        start=y['day'].astype(np.int64)*54+y['buy']
        end=y['day'].astype(np.int64)*54+y['sell']
        for k,r in b.items():
            for a in r:
                d,j=int(a['day']),int(a['j'])
                sizes[k,d,j]=1
                if k not in 'ABCT':
                    continue
                t=entry[k][d,j]
                now=54*d+t
                active=(y['j']==j)&(y['q']>0)&(start<now)
                sold=end[active].max() if active.any() else -1
                live=sold>=now
                lock=raw[0][max(p.first,p.first+d-4):p.first+d,j].any()
                first=raw[1][p.first+d,j]
                f=int(first) if first<=t else 0
                assert (a['occupied'],a['last_sale'],a['frozen'],a['first_x'])==(live,-1 if live else sold,lock,f)
                sizes[k,d,j]=int(dict(A=not live,B=0<=sold<d*54,C=not (lock or f),T=True)[k])
        p.check_weight=lambda k,d,j,prior:sizes[k,d,j]
    p.snapshot=snapshot
    def extra(b,v,cfg):
        for k in 'ABCT':
            x=b[k]
            for field,m in [('before',x['occupied']),('later',~x['occupied'])]:
                assert np.array_equal(overlap(p,x[m],b['X']),v[k][field])
            assert v[k]['orders']==sum(x['effective']==0)
    return joined(p,entry,'X',4,extra)
