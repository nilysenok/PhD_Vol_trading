import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug393_395 import parts,daily


@pytest.mark.parametrize('n',[393,394,395])
def test_direct(n):
    m = np.random.default_rng(42).normal(size=(26,51))
    x = m[-23:-1].ravel()
    t = np.median(abs(x))
    m[-1,0] = t
    grp = lambda a: a<0 if n==394 else (abs(a)>t if n==395 else a!=0)
    r = m*np.where(grp(m),2.,.5)
    z = parts(r,m,n)
    np.testing.assert_allclose(z[-1,1:],0,atol=1.e-13)
    r[-1] *= 3
    changed = parts(r,m,n)
    np.testing.assert_array_equal(changed[:-1],z[:-1])
    np.testing.assert_allclose(changed[-1],z[-1,0]*np.array([1.,4.,4.]),atol=1.e-13)
    assert np.isnan(parts(0*r,m,n)).all()
    m[:] = 1.
    m[-1] = -2.
    np.testing.assert_array_equal(parts(m,m,n)[-1],[4.,0.,0.])


def test_days():
    idx = pd.DatetimeIndex([d+pd.Timedelta(minutes=600+10*j)
                            for d in pd.date_range('2015-01-01',periods=90) for j in range(51)])
    r = pd.Series(1.,index=idx)
    assert len(daily(r,r,393))==5
    r.iloc[2]=np.nan
    assert len(daily(r,r,393))==4
