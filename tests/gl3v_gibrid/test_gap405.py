import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug405_407 import complete,daily,market


def bars():
    return pd.DataFrame(dict(timestamp=pd.date_range('2015-03-01 10:00',periods=51,freq='10min'),
                             open=2.,close=2.,high=4.,low=1.))


def test_units():
    v = bars()
    w = v.copy()
    w.timestamp += pd.Timedelta(days=1)
    w[['open','close','low','high']] *= 100
    a = complete(pd.concat([w,v])).assign(m=0.)
    assert len(a)==100
    assert complete(v.iloc[1:]).empty
    for n in (405,406,407):
        assert daily(a,n).eq(0.).all().all()


def test_direction():
    for price,j in [(1.,1),(4.,2)]:
        v = bars()
        v.loc[1,'open'] = price
        a = complete(v).assign(m=0.)
        x = daily(a,405).iloc[0]
        np.testing.assert_allclose(x.iloc[[0,j]],[.5,-1])
        np.testing.assert_allclose(daily(a,406),[[.5,0,0]])
        np.testing.assert_allclose(daily(a,407),[[0,.5,-1]])


def test_self():
    a = pd.DataFrame([[2.]+[1.]*12])
    assert market(a).iloc[0,0]==1
    assert market(a.iloc[:,:12]).isna().all().all()


def test_zero_own_nonzero_market():
    a = complete(bars()).assign(m=.01)
    np.testing.assert_array_equal(daily(a,407),np.zeros((1,3)))
