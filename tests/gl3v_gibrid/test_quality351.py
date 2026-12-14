import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug351_353 import measures,features


def test_concentration_and_alternation():
    raw = pd.DataFrame(dict(timestamp=pd.date_range('2015-01-12 10:00',periods=51,freq='10min'),
                            open=1.,close=np.exp(.1*(-1.)**np.arange(51)),low=.8,high=1.2))
    q = measures(raw)
    assert q[352].iat[0]<1e-20
    np.testing.assert_allclose(q[351],1/np.sqrt(51))
    np.testing.assert_allclose(q,measures(raw.set_index('timestamp').mul(100).reset_index()))
    raw.loc[1:,'close'] = 1.
    assert np.isclose(measures(raw)[351].iat[0],1.)


def test_age_and_new_data():
    a = pd.Series(np.arange(30.),index=pd.date_range('2016-01-01',periods=30))
    p = pd.DataFrame(dict(ticker='A',date=a.index[[1,5,22]]))
    _,x = features(p,{'A':a})
    np.testing.assert_allclose(x,[[0,0,0],[4,1.5,0],[21,18.5,8]])
    a.iloc[22:] = -1.
    np.testing.assert_array_equal(x,features(p,{'A':a})[1])
