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


def verify414(p,sig):
    from series08.verify_horizon import verify
    from series07.verify_sales import compare
    times={h:standard(p,h) for h in range(10,44,3)}
    def first(i,j,b):
        return min([h+54*d for h,m in times.items() for d in range(4) if m[i+d,j] and h+54*d>b+3],default=-1)
    def choice(p,k,i,j,lag,o,q,cost,cfg):
        row=i-p.first,j
        t=first(i,j,int(sig[k+'entry'][row])+cfg.delay)
        if lag is not None:
            return 224
        if t<0:
            return 440
        if k=='A':
            return 224
        d,h=divmod(t,54)
        block=sorted(p.close[i+d,j,h-9:h-3])
        target=(block[2]+block[3])/2
        if k=='C':
            target=max(target,sig[k+'reference'][row])
        for r in range(t,54*(4 if k=='B' else 7)):
            if p.close[i+r//54,j,r%54]>=target:
                return 440 if k=='B' else max(224,(r//54+1)*54+8)
        return 224 if k=='B' else 440
    entries=verify(p,sig,choice)
    prior=p.prove_pairs
    def proof(b,v,cfg):
        prior(b,v,cfg)
        saved=b['T'].copy()
        for i,r in enumerate(saved):
            if r['nday']==-1:
                saved[i]=b['U'][i]
        for k,r in b.items():
            for a in r:
                t=first(p.first+int(a['day']),a['j'],int(a['buy'])) if k!='X' and a['q'] else -1
                assert t==a['fresh']
            if k in 'ABC':
                compare(p,r,saved,v[k]['previous'])
                unaltered=(r['fresh']==-1)&(r['nday']==-1)&(r['q']>0)
                assert np.array_equal(r['net'][unaltered],b['U']['net'][unaltered])
                assert v[k]['repeat']==[int(unaltered.sum()),(saved['net']-b['T']['net'])[unaltered].sum()/100]
    p.prove_pairs=proof
    return entries
