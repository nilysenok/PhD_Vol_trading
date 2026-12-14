import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug195_197 import scale
from models_v2.gl3v.gibrid.select66 import split


def test_normalized():
    v = pd.DataFrame(dict(ticker=range(17),tp=pd.Timestamp('2018-05-01'),y=[8.]+[2.]*16))
    for j in range(126,132):
        v[j] = 1 if j<129 else 2
    for n in (195,196,197):
        q = scale(v,n).q
        assert q.iloc[0]>q.iloc[1]
        np.testing.assert_allclose(q.mean(),1.)
    np.testing.assert_allclose(scale(v,196).q,scale(v,197).q)


def test_validation_crossing():
    p = pd.DataFrame(dict(date=pd.to_datetime(['2017-12-01','2017-12-28','2018-01-03']),
                          tp=pd.to_datetime(['2017-12-30','2018-01-10','2018-02-01'])))
    tr,va = split(p,2018,126)
    assert list(tr.index)==[0] and list(va.index)==[2]
