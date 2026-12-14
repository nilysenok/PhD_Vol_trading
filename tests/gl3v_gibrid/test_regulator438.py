import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug438_440 import weight


def panel():
    d = pd.date_range('2014-01-01',periods=5).repeat(2)
    return pd.DataFrame(dict(date=d,tp=d+pd.Timedelta(days=1),ticker=['a','b']*5,
                             B=[.1,-.1]*5,rv=[2.,1.]*5,H152_P22=1.))


@pytest.mark.parametrize('n',[438,439,440])
def test_time(n):
    p = panel()
    f = np.exp(p.B)
    a = weight(p,f,n)
    np.testing.assert_array_equal(a[:4],0.)
    p.loc[p.tp>=p.date.iloc[6],'rv'] = 1.e6
    np.testing.assert_array_equal(a[:8],weight(p,f,n)[:8])


def test_common_day():
    p = panel()
    f = np.exp(p.B)
    d = p.rv-p.rv/f-p.B
    m = (d/(1+abs(d))).iloc[:2].mean()
    np.testing.assert_allclose(weight(p,f,438)[4:6],m/(1+m))
    a = weight(p,f,439)
    assert a[4]>0 and a[5]==0
    np.testing.assert_allclose(weight(p,f,440),a)
    p.loc[p.ticker=='b','B'] = 0.
    np.testing.assert_allclose(weight(p,np.exp(p.B),440),a)


def test_decimal439():
    from decimal import Decimal as D, localcontext
    p = panel().iloc[::-1].reset_index(drop=True)
    f = np.exp(p.B)
    a = weight(p,f,439)
    with localcontext() as ctx:
        ctx.prec = 55
        for i,row in p.iterrows():
            def loss(x):
                return x-x.ln()-1
            L = D(0)
            for j in p.index[(p.ticker==row.ticker)&(p.tp<row.date)]:
                y = D.from_float(float(p.rv[j]))
                delta = loss(y)-loss(y/D.from_float(float(f[j])))
                L += (1+delta/(1+abs(delta))).ln()
            assert a[i]==float(1-(-max(D(0),L)).exp())
