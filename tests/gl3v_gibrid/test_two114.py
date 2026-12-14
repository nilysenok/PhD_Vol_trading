import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug114_116 import observations,predict


def panel():
    d = pd.date_range('2015-03-10',periods=90).repeat(17)
    return pd.DataFrame(dict(ticker=np.tile(np.arange(17),90),date=d,tp=d+pd.Timedelta(days=5),
                             P=1.,rv=2.))


@pytest.mark.parametrize('n',[114,115,116])
def test_availability(n):
    p = panel()
    t = p.date.unique()[77]
    q = p.copy()
    q.loc[q.tp.ge(t),'rv'] = 1.e-6
    q1 = predict(q,n)
    for k,g in predict(p,n).items():
        pd.testing.assert_series_equal(g.M[p.date.le(t)],q1[k].M[p.date.le(t)])
        assert g.M.iloc[-1]==pytest.approx(np.sqrt(2))
        assert g.M.iloc[-1]!=q1[k].M.iloc[-1]
        assert g.M.iloc[(int(k[1:])+4)*17]==1.


def test_leave_one():
    p = panel()
    p.loc[p.ticker.eq(0),'rv'] = 4.
    _,u = observations(p,116)
    np.testing.assert_allclose(u[0],2.)
    np.testing.assert_allclose(u[1],2.**(-1/16))
