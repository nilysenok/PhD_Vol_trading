import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug492_494 import measure,market,daily


def test_response():
    r = np.array([[0.,2.,0.],[0.,0.,0.]])
    m = np.array([[-1.,0.,3.],[0.,0.,0.]])
    f = r==0
    v = measure(r,m,f,False)
    np.testing.assert_array_equal(v,np.array([[1,-4,4],[0,0,0]])/14)
    np.testing.assert_array_equal(v,measure(-r,-m,f,False))
    np.testing.assert_array_equal(v,measure(r[:,::-1],m[:,::-1],f[:,::-1],True))
    assert measure(r,m,f,True)[0,1]==12/14


def test_missing_market():
    p = pd.DataFrame([[50]+[1]*12,[50]+[1]*11+[np.nan]])
    m = market(p)
    assert m.iloc[0,0]==1 and np.isnan(m.iloc[1,0])


def test_days():
    t = pd.date_range('2014-06-02 10:00',periods=51,freq='10min')
    a = pd.Series(np.arange(102.),index=t.append(t+pd.Timedelta(days=1)))
    flag = a.eq(0)
    v = daily(a,a+1,flag,False)
    a.iloc[51:] = np.nan
    pd.testing.assert_frame_equal(v.iloc[:1],daily(a,a+1,flag,False))
