import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug153_155 import factors


@pytest.mark.parametrize('n',[153,154,155])
def test_causal(n):
    t = pd.Timestamp('2018-03-01')
    d = pd.DataFrame([(i,t+pd.Timedelta(days=j),1+i/10+j/100) for j in (-22,-1,0,1) for i in range(13)],
                     columns=['ticker','tp','rv']).sample(frac=1,random_state=5)
    d = d.assign(date=d.tp-pd.Timedelta(days=1),M=1.,L=1.,D=0.)
    q = pd.DataFrame(dict(ticker=[0,13],date=[t,t]))
    r = factors(q,d,n)
    for k,v in factors(q,d[d.tp<t],n).items():
        np.testing.assert_array_equal(v,r[k])
        a = np.array([.78,.99])
        if n==155:
            a = a/(a+.65)
        w = 2.**(-np.array([22.,1.])/(63 if n==153 else 22))
        np.testing.assert_allclose(v,[(k+w@a)/(k+w.sum())*(k+2)/(k+a.sum()),1.])


def test_too_few_peers():
    d = pd.DataFrame(dict(ticker=range(12),date=pd.Timestamp('2018-02-01'),
                          tp=pd.Timestamp('2018-02-02'),M=1.,L=1.,D=0.,rv=3.))
    for v in factors(d.assign(date=pd.Timestamp('2018-02-03')),d,155).values():
        assert (v==1).all()
