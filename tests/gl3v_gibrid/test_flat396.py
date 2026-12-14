import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug396_398 import classify,daily,center,market,features


def sample():
    return pd.DataFrame(dict(timestamp=pd.date_range('2015-01-01 10:00',periods=51,freq='10min'),
        open=2.,close=[3.]*17+[2.]*34,low=2.,high=[3.]*34+[2.]*17))


def test_grid():
    a = classify(sample())
    np.testing.assert_allclose(daily(a,396).iloc[0],[1/3,1/3,1])
    assert daily(a.iloc[1:],396).empty
    with pytest.raises(ValueError):
        daily(a.shift(freq='1min'),396)
    with pytest.raises(ValueError):
        classify(sample().assign(high=2.))


def test_pairs():
    a = classify(sample())
    for i,k in enumerate([17,17,34]):
        assert daily(a,397).iloc[0,i]==pytest.approx((k-1)/50-k*(k-1)/2550)
    assert daily(a*0+1,397).eq(0).all().all()


def test_exclude():
    a = pd.DataFrame([[1.]+[0.]*12])
    assert market(a).iloc[0,0]==0
    assert market(a.iloc[:,:12]).isna().all().all()


def test_past():
    a = pd.DataFrame(np.arange(300).reshape(100,3),index=pd.date_range('2015-01-01',periods=100))
    p = pd.DataFrame(dict(ticker=['A'],date=[a.index[90]]))
    assert center(a).index.min()==a.index[63]
    expected = features(p,22,{'A':center(a)})[1]
    a.iloc[90:] = -999
    np.testing.assert_allclose(expected,96.)
    np.testing.assert_array_equal(features(p,22,{'A':center(a)})[1],expected)
