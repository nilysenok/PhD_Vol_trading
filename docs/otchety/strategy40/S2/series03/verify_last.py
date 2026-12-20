"""Last four funding and execution tests."""
import numpy as np
from .verify import check,validate
from .verify_orders import recovery


def verify174(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    ok=np.zeros_like(e)
    for i,j in zip(*np.where(e)):
        d=i-p.first
        g=(p.days[d+1]-p.days[d]).days
        r=p.rf[d]*g/((p.days[d]-p.days[d-1]).days if d else 1)
        w=[]
        for k in (8,46):
            a=[p.low[t,j,k]*p.volume[t,j,k] for t in range(i-40,i) if p.present[t,j,k] and p.present[t,j,53]]
            w.append(np.median(a[-20:]) if len(a)>=20 else 0)
        ok[i,j]=min(w)*17>=1e8*(1+.0014+r)
        assert sig['Bweight'][d,j]==1/g
    for k in 'ABCD':
        check(p,sig,k,z,s,e,ok if k=='C' else e)
        if k!='B':
            assert np.all(sig[k+'weight']==(.5 if k=='A' else 1))


def verify175(p,sig):
    z,s,e,_=recovery(p)
    p.hold=e
    for k in 'ABCDTU':
        check(p,sig,k,z,s,e)
    for i,j in zip(*np.where(e)):
        def turn(t,h):
            return p.low[t,j,h]*p.volume[t,j,h]
        v=[turn(t,1) for t in range(i-39,i+1) if p.present[t,j,53] and p.present[t,j,1]]
        liquid=len(v)>=20 and turn(i+1,1)*2>=np.median(v[-20:])
        d=i-p.first
        assert sig['Banchor'][d,j]==(8 if liquid else 2) and sig['Uanchor'][d,j]==10
        assert sig['Aanchor'][d,j]==p.close[i,j,45]
        count=lambda h,a:sum(not(turn(t,h)*17>=1.e8) for t in range(a-20,a))
        half=min(count(46,i-1),count(8,i))>=5
        for k in 'ABCDTU':
            assert sig[k+'weight'][d,j]==(.5 if k=='C' and half else 1.)
