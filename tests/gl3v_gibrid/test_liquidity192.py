import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug192_194 import daily,align


def test_reversals():
    t = pd.date_range('2018-01-01 10:00',periods=24,freq='10min')
    p = pd.DataFrame(dict(timestamp=t,open=2.,high=3.,low=1.,close=[3.,1.,2.]*8,volume=1.))
    d = daily(p.sample(frac=1,random_state=1))
    np.testing.assert_allclose(d.iloc[0],[8/23,112/48**2,1/3])
    assert daily(p.iloc[1:]).empty
    assert daily(p.assign(volume=0.)).empty


def test_prefix():
    t = pd.date_range('2018-01-01',periods=3)
    d = pd.DataFrame({192:[0.,1.,0.]},index=t)
    p = pd.DataFrame(dict(date=t,ticker='A'))
    x = align(p,{'A':d},192)
    np.testing.assert_array_equal(x,align(p,{'A':d.iloc[:2]},192))
    np.testing.assert_allclose(x[-1],[2,0,0])
