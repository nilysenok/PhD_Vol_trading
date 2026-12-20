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
