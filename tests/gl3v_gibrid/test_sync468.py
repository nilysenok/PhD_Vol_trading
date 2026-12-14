import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug468_470 import group_energy,contrast,features,daily


@pytest.mark.parametrize('n,count',[(468,1),(469,3),(470,6)])
def test_sync(n,count):
    d = np.ones((1,51,17))
    d[:,0,:count] = 4
    lim = np.ones((1,17))
    ok,z = group_energy(d,lim,n)
    assert ok.all() and z[:,:,1].sum()==count and z[:,:,2].sum()==count*3
    np.testing.assert_array_equal(group_energy(d[:,:,::-1],lim,n)[1],z[:,::-1])
    d[:,0,0],d[:,1,0] = 1,4
    if n!=468:
        assert group_energy(d,lim,n)[1][0,0,1]==0
    lim[:,:5] = 0
    assert not group_energy(d,lim,n)[0].any()


def test_windows():
    days = pd.date_range('2014-01-01',periods=69)
    ix = (days.to_numpy()[:,None]+np.arange(600,1101,10).astype('timedelta64[m]')).ravel()
    d = pd.DataFrame(np.ones((len(ix),17)),index=ix)
    d.iloc[63*51,0] = 20
    p = pd.DataFrame(dict(ticker=0,date=[days[-2],days[-1],days[-1]+pd.Timedelta(days=8)]))
    def calc():
        return features(p,1,{0:contrast(daily(d,468)[0],5)})[1]
    x = calc()
    assert not x[0].any() and not x[2].any() and x[1,1]==1/255
    assert x[1,0]>0 and x[1,2]>0
    d.iloc[-51:] = 0
    np.testing.assert_array_equal(x,calc())
