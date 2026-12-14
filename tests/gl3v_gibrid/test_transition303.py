import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug303_305 import transition


def test_lag_and_cold_start():
    d = pd.date_range('2018-01-01',periods=23)
    h = pd.DataFrame(dict(ticker="A",tp=d,state=np.arange(23)%8))
    p = pd.DataFrame(dict(ticker=["A","A","B"],date=[d[0],d[-1],d[-1]],state=[4,5,3]))
    for lag in (1,5,22):
        expected = [36,8*((22-lag)%4)+5,35]
        np.testing.assert_array_equal(transition(p,h.iloc[::-1],lag),expected)
        np.testing.assert_array_equal(transition(p,h.iloc[:-1],lag),expected)
