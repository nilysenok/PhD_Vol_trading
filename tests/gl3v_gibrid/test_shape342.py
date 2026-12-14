import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug342_344 import shape,features


def test_reverse_and_gaps():
    x = pd.DataFrame(dict(timestamp=pd.date_range('2015-02-02 10:00',periods=51,freq='10min'),
                          open=1.,close=np.exp(np.arange(51)/100),low=1.,high=2.))
    a = shape(x)
    b = shape(x.assign(close=x.close.to_numpy()[::-1]))
    assert shape(x.iloc[1:]).empty and shape(x.assign(close=1.)).empty
    np.testing.assert_allclose(a[342],1-b[342])
    np.testing.assert_allclose(a[[343,344]],b[[343,344]])


def test_lag_and_stale():
    a = pd.DataFrame(1.,index=pd.date_range('2015-01-01',periods=11),columns=range(17))
    p = pd.DataFrame({'ticker':0,'date':a.index[[5,10]]})
    v = features(p,5,a)[1]
    a.iloc[5:] = 9999.
    np.testing.assert_array_equal(features(p,5,a)[1][0],v[0])
    assert not features(p,1,a.iloc[:3])[1][1].any()
    assert not features(p,1,a.iloc[:,:11])[1].any()
