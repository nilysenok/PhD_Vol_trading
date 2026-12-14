import numpy as np
import pandas as pd
from decimal import Decimal as D
from models_v2.gl3v.gibrid.precision453 import daily,fit


def test_window():
    v = np.full((65,8),D(0))
    assert not daily(v).any()
    v[0,7] = D(1)
    v[1,:7] = D(1)
    v[63,:7] = D(1)
    assert list(daily(v)[0])==[D(3),D(3),D(0)]


def test_maturity():
    dates = pd.date_range('2015-01-01',periods=3)
    p = pd.DataFrame(dict(ticker='T',date=dates,tp=dates+pd.Timedelta(days=1),rv=[2,4,8],H152_P22=1))
    v = np.full((3,3),D(0))
    v[:,0] = D(1)
    for k,b,j in fit(p,v):
        assert j[0]==j[1]==0
        np.testing.assert_allclose(j[2],(1+k/18)/(1+k),atol=1.e-15)
        assert not b[1:].any()
