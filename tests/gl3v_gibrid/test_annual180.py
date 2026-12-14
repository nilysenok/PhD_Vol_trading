import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug180_182 import annual


def test_window():
    p = pd.DataFrame(dict(ticker=range(17),date=pd.Timestamp('2024-02-28')))
    d = pd.DataFrame(dict(ticker=[0,0,1,1,2],kind=[0,0,1,2,0],
                 known=pd.to_datetime(['2023-02-28','2022-02-28','2023-03-31','2023-04-01','2024-03-01'])))
    a = annual(p,d,1)
    assert a[180][0,0]==1
    assert a[180][1,1]==pytest.approx(np.exp(-31/7))
    assert a[180][1,2]==0
    assert a[181][0,0]==pytest.approx(2/3)
    np.testing.assert_allclose(a[182][0],[1,.5,0])
    np.testing.assert_allclose(a[182][1],[0,0,2/48])
    for n,x in annual(p,d.iloc[:-1],1).items():
        np.testing.assert_array_equal(x,a[n])
