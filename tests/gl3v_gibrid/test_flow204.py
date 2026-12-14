import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug204_206 import daily,align


def test_sign_volume():
    t = pd.date_range('2018-01-01 10:00',periods=24,freq='10min')
    p = pd.DataFrame(dict(timestamp=t,open=2.,high=4.,low=1.,close=[4.,1.,2.]*8,volume=1.))
    d = daily(p.sample(frac=1,random_state=1))
    np.testing.assert_allclose(d.iloc[0],[3/7,3/np.sqrt(35),5/7])
    np.testing.assert_allclose(daily(p.assign(close=2.)).iloc[0],0.)
    assert daily(p.assign(volume=0.)).empty


def test_lag():
    t = pd.date_range('2018-01-01',periods=3)
    d = pd.DataFrame({204:[-1.,1.,0.]},index=t)
    p = pd.DataFrame(dict(date=t,ticker='A'))
    x = align(p,{'A':d},204)
    np.testing.assert_array_equal(x,align(p,{'A':d.iloc[:2]},204))
    np.testing.assert_allclose(x[-1],[1,0,0])
