"""Independent calculation of multi-session reference changes."""
import numpy as np
import pandas as pd
from check_signals import robust
from series02.verify import old_median
from .verify import reserve


def components(p):
    y=pd.DataFrame(p.close[:,:,45])
    i=pd.Series(p.market[:,45,3])
    x=np.log(y/y.shift(5))
    u=np.log(i/i.shift(5))
    valid=(y.diff()<0).rolling(5).sum()>=4
    base=(x<0)&valid&(y.rolling(6).count()==6)
    return y,i,x,u,base


def delayed(p,sig,k,z,base):
    s=robust(z)
    a=base&(z<0)&(z<old_median(z)-2*s)&(s>0)
    e=np.roll(reserve(p,a,5),1,0)
    for field,v in [('signal',e),('accept',e)]:
        assert np.array_equal(sig[k+field],v[p.first:])
    for name,v in [('shock',z),('scale',s),('reference',p.close[:,:,45])]:
        assert np.allclose(sig[k+name],v[p.first-1:-1],equal_nan=True,rtol=0,atol=1.e-12)
    assert np.isposinf(sig[k+'target']).all()
    assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==224)


def verify186(p,sig):
    y,i,x,u,base=components(p)
    d=np.log(y/y.shift())
    m=np.log(i/i.shift())
    b=d.rolling(60).cov(m).div(m.rolling(60).var(),axis=0).shift(5)
    r=np.log(y/p.open[:,:,1]).sub(np.log(i/p.market[:,1,0]),axis=0)
    h=r.rolling(5).sum()
    diff=x.sub(u,axis=0)
    for k,w in zip('ABCD',(x-b.mul(u,axis=0),diff,h,diff)):
        a=base.to_numpy().copy()
        if k=='B':
            a&=u.values[:,None]>0
        delayed(p,sig,k,w.values,a)
    return {k:8 for k in 'ABCD'}
