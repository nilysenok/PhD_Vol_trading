import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug474_476 import aligned,features


@pytest.mark.parametrize('n,delta',[(474,0),(475,-1),(476,1)])
def test_shift(n,delta):
    r = np.zeros((1,51,2))
    r[:,10,:] = [-1,1]
    z = np.ones((1,50))
    z[0,9+delta] = 100
    def test(x,y):
        return aligned(x,x!=0,x*x,None,y,n)[0]
    np.testing.assert_array_equal(test(r,z),[[1,0,1],[0,1,1]])
    np.testing.assert_array_equal(test(r,z),test(-r,-z))
    assert not test(np.roll(r,1,axis=1),z).any()
    assert not test(np.roll(r,-10,axis=1),np.roll(z,-10-delta,axis=1)).any()
    if delta:
        assert not test(np.roll(r,-9 if delta<0 else 40,axis=1),
                        np.roll(z,39 if delta<0 else -10,axis=1)).any()


def test_stale():
    dates = pd.to_datetime(['2018-01-01','2018-01-09'])
    p = pd.DataFrame(dict(date=dates,ticker='a'))
    t = {'a':pd.DataFrame(np.ones((2,3)),index=dates)}
    assert not features(p,1,t)[1].any()
