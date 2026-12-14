import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug333_335 import memory,scale


def test_cuts():
    d = pd.date_range('2015-01-01',periods=279)
    p = pd.DataFrame(dict(ticker=0,date=d))
    y = pd.DataFrame(1.,index=d,columns=[0])
    q,x = memory(p,5,y)
    assert q.source_date.isna().sum()==1
    for i,first in enumerate([5,22,252]):
        np.testing.assert_array_equal(x[:first,i],0.)
        np.testing.assert_allclose(x[first:,i],1.)
    y.iloc[-1,0] = 100.
    np.testing.assert_array_equal(memory(p,5,y)[1],x)


def test_center():
    p = pd.MultiIndex.from_product([pd.date_range('2015-01-01',periods=300),range(17)],
                                    names=['date','ticker']).to_frame(index=False).assign(rv=1.,jump=.1)
    for n in (333,334,335):
        y = scale(p,n)
        assert len(y)==26
        np.testing.assert_array_equal(y.to_numpy(),0.)
