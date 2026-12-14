import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug327_329 import probabilities,memory


def test_observation_cut():
    s = np.array([[0,2],[1,2],[3,1],[3,0]])
    a = probabilities(s)
    np.testing.assert_allclose(a.sum(axis=3),1.)
    np.testing.assert_allclose(a[0],.25)
    np.testing.assert_array_equal(a[:3],probabilities(s[:3]))
    assert a[1,0,0,1]>a[1,1,0,1]>.25
    d = pd.date_range('2018-01-01',periods=4)
    t = pd.DataFrame(s,index=d)
    p = pd.DataFrame(dict(ticker=0,date=d))
    for h in (1,5,22):
        q,x = memory(p,h,t,a)
        assert list(q.stateNow)==[-1,0,1,3]
        np.testing.assert_array_equal(x,memory(p,h,t.iloc[:-1],a[:3])[1])
        np.testing.assert_array_equal(x[:2],0.)
        direct = np.linalg.matrix_power(a[2,0],h+1)
        np.testing.assert_allclose(x[-1,2],direct[3,3]-direct[0,3])
