import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug402_404 import parts,daily,market


def test_impulse():
    r = np.zeros((2,51))
    m = r.copy()
    r[:,3] = [-1,1]
    m[:,:3] = [1,1,100]
    m[:,4:7] = [3,0,3]
    np.testing.assert_array_equal(parts(r,m,402),np.zeros((2,3)))
    np.testing.assert_array_equal(parts(r,m,403),[[.5,0,.5],[0,.5,.5]])
    r[:,0:3] = 1
    np.testing.assert_array_equal(parts(r,m,402),[[-1,0,1],[0,-1,1]])


def test_control():
    r = np.random.default_rng(42).normal(size=(1,51))
    expected = np.zeros(3)
    for i in range(3,48):
        j = (i-3+22)%45+3
        a,b = [np.median(abs(r[0,k:k+3])) for k in (j-3,j+1)]
        x = r[0,i]
        z = x*x*(b-a)/(a+b)
        expected[int(x>0)] += z
        expected[2] += abs(z)
    np.testing.assert_allclose(parts(r,r,404)[0],expected/np.sum(r[:,3:48]**2))


def test_history():
    idx = pd.DatetimeIndex([t+pd.Timedelta(minutes=600+i*10)
        for t in pd.date_range('2015-03-01',periods=69) for i in range(51)])
    r = pd.Series(np.random.default_rng(5).normal(size=len(idx)),index=idx)
    m = r.copy()
    m.iloc[0] = np.nan
    a = daily(r,m,403)
    assert len(a)==5
    m.iloc[-51:] = 10
    pd.testing.assert_frame_equal(a.iloc[:-1],daily(r,m,403).iloc[:-1])
    assert market(pd.DataFrame([[2.]+[1.]*12])).iloc[0,0]==1
