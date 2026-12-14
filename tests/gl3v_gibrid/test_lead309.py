import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug309_311 import daily,signals,market


def test_direction_and_coverage():
    t = pd.date_range('2018-01-01 10:00',periods=25,freq='10min')
    z = np.random.default_rng(42).normal(size=len(t))
    r = pd.DataFrame(np.tile(z[:,None],(1,13)),index=t)
    r[0] = np.roll(z,1)
    np.testing.assert_allclose(market(r)[0],z)
    np.testing.assert_allclose(daily(r,-10)[0],1.)
    assert daily(r,10)[0].item()<.99
    assert daily(r.iloc[:24],-10).isna().all(axis=None)
    assert daily(r.iloc[:,:12],0).isna().all(axis=None)


def test_past_only():
    d = pd.date_range('2018-01-01',periods=23)
    v = pd.DataFrame(dict(A=np.arange(23.)),index=d)
    p = pd.DataFrame(dict(ticker="A",date=[d[0],d[1],d[-1]]))
    np.testing.assert_allclose(signals(p,v),[[0,0,0],[0,0,0],[21,19,10.5]])
    np.testing.assert_array_equal(signals(p,v),signals(p,v.iloc[:-1]))
