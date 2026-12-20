"""Independent calculation, delayed arrivals and clipping on an artificial calendar."""
import numpy as np
from . import fourth, check_fourth, issue
from .issue import compare


def test():
    rng=np.random.default_rng(1284)
    T=140
    live=rng.random((T,17))>.16
    live[:40,3:]=False
    live[:40,1:3]=False
    live[:,0]=True
    dates=np.arange(T)+issue.START_DAY
    for rv in [np.ones((T,17)),np.exp(rng.normal(0,1.3,size=(T,17))),np.full((T,17),.01)]:
        rv[~live]=0.
        rv[55,3]=0.
        idx,seen=fourth.certify(rv,live,dates)
        for h,i in zip([1,5,22],idx):
            assert np.flatnonzero(i[:,0]>=0)[0]==h+1
        for value in (1.,.05,20.):
            K=np.full((10,3,T,17),value)
            a=fourth.combine(K,idx,seen)
            b=check_fourth.combine(K,idx,seen)
            compare(a,b,'SYNTH')
            compare(a[:,:,:51],fourth.combine(K[:,:,:51],idx[:,:51],seen[:,:51]),'CUT')
            assert np.max(a/K[0])<=2.00001 and np.min(a/K[0])>=.49999
            assert np.all(a[30:40,:,:40,0]==value)
            assert np.all(a[40:,:,:40]==value)
            if value==20. and rv.max()<=1:
                assert a[0,0,-1,0]==10.
            if value==.05 and rv.max()==1:
                assert a[0,0,-1,0]==.1
    print('PASS 50 × 3 × 17 with missing keys, missing labels, cold start and both bounds')


if __name__=='__main__':
    test()
