import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug363_365 import impulses,peer,features


def test_edges_and_tie():
    r = np.zeros((2,51))
    r[0,[6,44]] = [-1,1]
    r[1,44] = 1
    s = np.ones_like(r)
    s[0,6] = 100
    s[1,44] = 100
    s[0,:6] = 0
    s[1,45:] = 0
    j,peak,w,d = impulses(r,s)
    np.testing.assert_array_equal(j,[0,38])
    np.testing.assert_array_equal(peak,[-1,1])
    np.testing.assert_array_equal(d[[0,1],j],[1.,-1.])


def test_peer_exclusion():
    ix = pd.date_range('2015-02-01',periods=3)
    a = {i:pd.DataFrame({0:float(i),1:2.},index=ix) for i in range(13)}
    a[1].iloc[0,0] = np.nan
    np.testing.assert_equal(peer(a,0,ix,np.array([0,0,1])),[np.nan,6.5,2])
    t = pd.DataFrame(1.,index=ix,columns=range(17))
    q = pd.DataFrame({'ticker':[0],'date':[ix[1]]})
    x = features(q,1,t)[1]
    t.loc[ix[1]:] = -1.
    np.testing.assert_array_equal(x,features(q,1,t)[1])
