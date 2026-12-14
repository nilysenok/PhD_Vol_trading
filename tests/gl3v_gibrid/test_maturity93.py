import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug93_95 import observation,transfer,series


def panel():
    d = pd.date_range('2016-01-01',periods=35).repeat(17)
    return pd.DataFrame(dict(date=d,tp=d+pd.Timedelta(days=1),ticker=np.tile(np.arange(17),35),P=1.,rv=16.))


@pytest.mark.parametrize('k',[1,5,22])
def test_maturity(k):
    p = panel()
    q = p.copy()
    t = p.date.unique()[26]
    q.loc[q.tp.ge(t),'rv'] = .01
    a = transfer(p,observation(p),k)
    b = transfer(q,observation(q),k)
    np.testing.assert_array_equal(a.M[p.date.le(t)],b.M[p.date.le(t)])
    assert a.M.iloc[17*k]==1 and a.M.iloc[17*(k+1)]==2
    assert a.M.iloc[-1]!=b.M.iloc[-1]


def test_consensus():
    d = pd.Series([-1.,1.,1.])
    history = {1:d,5:-d,22:d}
    assert series(history,1,95).eq(0.).all()
    pd.testing.assert_series_equal(series(history,1,94),-d)
    assert observation(panel().query('ticker<11')).empty
