import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug495_497 import measure,daily


@pytest.mark.parametrize('n',[495,496,497])
def test_mirror(n):
    o = np.array([[1.,8.,1.],[2.,2.,2.]])
    h = np.array([[2.,16.,1.],[2.,2.,2.]])
    l = np.array([[1.,4.,.5],[2.,2.,2.]])
    x = measure(o,o,h,l,n)
    np.testing.assert_allclose(x[:,[1,0,2]],measure(1/o,1/o,1/l,1/h,n))
    assert not x[1].any()
    if n==497:
        np.testing.assert_allclose(x[0],np.array([1.,1.,1.])/6)
    t = pd.date_range('2014-06-02 10:00',periods=51,freq='10min')
    p = pd.DataFrame(dict(timestamp=t.append(t+pd.Timedelta(days=1)),
                          open=1.,close=1.,high=2.,low=.5))
    v = daily(p,n)
    p.loc[51:,'close'] = 2.
    pd.testing.assert_frame_equal(daily(p,n).iloc[:1],v.iloc[:1])
