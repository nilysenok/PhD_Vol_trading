import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug198_200 import triples,align


def test_resolved():
    t = pd.date_range('2019-01-01',periods=3)
    p = pd.DataFrame(dict(ticker='X',date=t))
    f = {h:pd.DataFrame(dict(ticker='X',date=t-pd.Timedelta(days=h),tp=t,rv=8.,H152_P22=v))
         for h,v in [(1,4.),(5,2.),(22,1.)]}
    d = triples(f)
    for n in (198,199,200):
        x = align(p,d,n)
        np.testing.assert_array_equal(x[0],0.)
        np.testing.assert_allclose(x[1:],np.log(2)**(1 if n==198 else 2))
        np.testing.assert_array_equal(x,align(p,d.iloc[:-1],n))
    f[22].loc[0,'rv']=1.
    with pytest.raises(AssertionError):
        triples(f)
