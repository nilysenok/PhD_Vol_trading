"""Reconcile quantity restrictions against independent historical observations."""
from fractions import Fraction
from statistics import median
import numpy as np
from .verify_day import clock_rows,ordinary,observations


def base(p,sig):
    def generate():
        for h,z,sc,masks in clock_rows(p):
            yield h,z,sc['A'],[masks[0]]*4
    return ordinary(p,sig,generate())


def verify287(p,sig):
    entry=base(p,sig)
    old=np.zeros(p.close.shape[:2],int)
    for t,y,scale,hit in observations(p):
        old[hit&(old==0)]=t+3
    def ceiling(k,i,j,cfg,normal):
        if k=='D' or not normal:
            return normal
        def value(t,h):
            px=p.high if cfg.upper else p.low
            return px[t,j,h]*p.volume[t,j,h]
        if k=='C':
            end=entry[k][i-p.first,j]
            return normal if all(sum(value(i,u) for u in range(h-3,h))>=3*float(normal)
                                 for h in (end,end-3)) else 0
        n=20 if k=='A' else 5
        v=[]
        for t in range(i-1,i-1-(40 if k=='A' else 120),-1):
            if k=='B' and not old[t,j]:
                continue
            h=8 if k=='A' else old[t,j]+cfg.delay
            if np.isfinite(p.close[t,j,-1]+p.open[t,j,h]):
                v.append(value(t,h))
                if len(v)==n:
                    threshold=median(v) if k=='A' else sorted(v)[1]
                    return min(normal,Fraction(str(threshold)))
        return 0 if k=='A' else normal
    p.verify_ceiling=ceiling
    return entry


def verify288(p,sig):
    entry=base(p,sig)
    def submitted(row,key,i,j,k,money,lot,cfg):
        a=entry[key][i-p.first,j]-3
        assert a+3+cfg.delay==k
        y=p.close[i,j,a+2]
        price=Fraction(str(y))
        if key=='B':
            price=Fraction(str(max(p.high[i,j,h] for h in range(a,a+3))))
        elif key=='A' or p.close[i,j,a-1]>=p.open[i,j,a-3] or p.close[i,j,a-1]<=y:
            price*=Fraction(201,200)
        q=(money//(lot*price*Fraction(10000+cfg.bp,10000)))*lot
        assert float(price)==row['guard'] and q==row['posted']
        o=p.open[i,j,k]
        reason=('sub_lot' if not q else 'no_open' if not np.isfinite(o)
                else 'guard' if Fraction(str(o))>price else '')
        if reason:
            assert row['status']==reason
            return None
        assert row['route']=='market'
        return o,q
    p.submitted=submitted
    previous=p.proof
    def proof(key,book,report):
        previous(key,book,report)
        a=book if key=='D' else book[book['status']=='no_budget']
        assert not a['posted'].any() and not a['guard'].any()
    p.proof=proof
    return entry


def verify289(p,sig):
    from .verify_later import neighbors
    from .verify_day import filtered
    from series04.verify import reserve
    groups=neighbors()
    history=list(clock_rows(p))
    raw=np.logical_or.reduce([v[3][0] for v in history])
    free=reserve(p,raw,4)
    blocked=np.zeros(len(raw),bool)
    used=np.zeros_like(raw)
    def generate():
        for h,z,sc,masks in history:
            d=masks[0]
            eligible=free&d
            free[eligible]=False
            if (h-7)%6==0:
                blocked[:]=False
            a,b,c=[np.zeros_like(d) for _ in range(3)]
            for i in np.flatnonzero(eligible.any(1)):
                names=np.flatnonzero(eligible[i])
                def score(j):
                    old=[p.low[u,j,h+3]*p.volume[u,j,h+3] for u in range(i-40,i)
                         if p.present[u,j,h+3] and p.present[u,j,53]]
                    return median(old[-20:]) if len(old)>=20 else -1.
                if not blocked[i]:
                    a[i,min(names,key=lambda j:z[i,j]/sc['A'][i,j])]=True
                    b[i,max(names,key=score)]=True
                    blocked[i]=True
                for j in names:
                    if not used[i,j]:
                        c[i,j]=True
                        used[i,[j,*groups.get(j,[])]]=True
            yield h,z,sc['A'],(a,b,c,d)
    return filtered(p,sig,generate())
