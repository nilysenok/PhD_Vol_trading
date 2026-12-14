import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug417_419 import relative,features


def test_scale():
    z = np.arange(1.,18.).reshape(1,-1)
    z[0,0] = 2.
    for n in (417,418,419):
        np.testing.assert_array_equal(relative(z*0+2,n),0.)
        np.testing.assert_allclose(relative(z,n).sum(),0.,atol=1.e-14)
    for n in (417,419):
        np.testing.assert_allclose(relative(z,n),relative(4*z,n))
    assert relative(z,419)[0,1]==(1.5-9)/8


def test_negative():
    z = np.ones((1,17))*.75
    z[0,0] = .25
    np.testing.assert_array_equal(relative(z,418),0.)


def test_lag():
    p = pd.DataFrame(dict(ticker=list(range(17))*2+[0],rv=[3.]+[1.]*34,H152_P22=1.,
        tp=pd.to_datetime(['2015-03-02']*17+['2015-03-04']*17+['2015-03-03'])))
    p['date'] = p.tp-pd.Timedelta(days=1)
    for n in (417,418,419):
        a,x = features(p,3,n)
        assert pd.isna(a.source_date.iloc[-1])
        assert a.source_date.iloc[17]==p.tp.iloc[0]
        u = relative(p.rv.iloc[:17].to_numpy()[None,:],n)
        assert x[17,0]==.5*u[0,0]
        np.testing.assert_allclose(x[17:34].sum(axis=0),0.,atol=1.e-14)
        q = p.copy()
        q.loc[17:,'rv'] *= 1e4
        np.testing.assert_array_equal(features(q,3,n)[1],x)
