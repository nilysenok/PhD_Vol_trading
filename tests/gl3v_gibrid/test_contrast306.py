import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug306_308 import contrast


def test_fallback_contrast():
    d = pd.date_range('2018-01-01',periods=6)
    p = pd.DataFrame(dict(ticker='A',date=d,tp=d+pd.Timedelta(days=1),rv=[2,2,.5,.5,.2,3],
                          H152_P22=1.,state=0,Sgroup=[32,32,8,8,8,32]))
    for k,u,r,b in contrast(p):
        np.testing.assert_array_equal(b[[0,1,2,3,5]],0.)
        assert b[4]<0
        np.testing.assert_allclose(b[4],np.log((1+u[4])/(1+r[4])))
