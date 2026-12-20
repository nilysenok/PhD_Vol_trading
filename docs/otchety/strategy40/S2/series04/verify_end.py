"""Reproduce the calendar replacements and final rules without importing their implementation."""
import numpy as np
from .verify_path import check_delay
from .verify import reserve
from .verify import source184


def verify211(p,sig):
    z,s,u,_=source184(p)
    months=p.calendar.to_period('M')
    for k,h in zip('ABC','DTU'):
        a,b=np.zeros_like(u),np.zeros_like(u)
        for j in range(u.shape[1]):
            past=[]
            for d in np.flatnonzero(u[:,j])+1:
                if k=='A':
                    t=d+5
                elif k=='B' and len(past)>=5:
                    v=sorted(np.diff(past[-5:]))
                    t=d+(v[1]+v[2]+1)//2
                elif k=='C':
                    t=next((x for x in range(d+1,len(u)) if months[x]!=months[d]),len(u))
                else:
                    t=len(u)
                past.append(d)
                if t+4<len(u) and not b[t-4:t+5,j].any():
                    a[d,j]=b[t,j]=True
        for key,f in ((k,a),(h,b)):
            assert np.array_equal(f,reserve(p,f,4))
            for field in ('signal','accept'):
                assert np.array_equal(sig[key+field],f[p.first:])
            for name,val in [('reference',p.close[:,:,45]),('scale',s),('shock',z)]:
                assert np.allclose(sig[key+name],val[p.first-1:-1],atol=1.e-12,rtol=0,equal_nan=True)
            assert np.all(sig[key+'weight']==1) and np.isposinf(sig[key+'target']).all()
            assert np.all(sig[key+'anchor']==224)
    return {k:2 for k in 'ABCDTU'}
