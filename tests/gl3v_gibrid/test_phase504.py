import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug504_506 import phases,calendar,align,predict


def test_impulse():
    x = np.zeros((25,17))
    x[18,1:] = 1.
    x[19,0] = 1.
    np.testing.assert_array_equal(phases(x)[0],[0,0,1])
    x[18:,:] = 0.
    x[11,0],x[19,1:] = 1.,1.
    np.testing.assert_array_equal(phases(x)[0],[1,1,0])
    assert phases(x[:23]) is None
    x[:,0] = 0.
    assert phases(x) is None


def test_future():
    days = pd.date_range('2018-02-01',periods=5)
    times = days.repeat(24)+pd.to_timedelta(np.tile(np.arange(24)*10,5),unit='m')
    b = pd.DataFrame(np.random.default_rng(42).normal(size=(120,17)),index=times)
    p = pd.DataFrame(dict(date=days,tp=days+pd.Timedelta(days=2),ticker=0,H152_P22=1.,rv=1.5))
    a = align(p,calendar(b,phases))
    ref = predict(p,a,504,[-1,1,1])
    for i,t in enumerate(days):
        bb = b.copy()
        bb.loc[t:] = 0.
        x = align(p,calendar(bb,phases))
        np.testing.assert_array_equal(x[i],a[i])
        q = p.copy()
        q.loc[p.tp>=t,'rv'] = 1.e6
        for k,r in predict(q,x,504,[-1,1,1]).items():
            assert r['H504_'+k][i]==ref[k]['H504_'+k][i]
            if i<=2:
                assert r['H504_'+k][i]==1.
