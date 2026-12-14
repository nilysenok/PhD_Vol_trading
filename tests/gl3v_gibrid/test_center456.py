import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug456_458 import inputs,signals,risk


@pytest.mark.parametrize('n',[456,457,458])
@pytest.mark.parametrize('h',[1,5,22])
def test_direct(n,h):
    d = pd.date_range('2014-01-01',periods=300)
    v = pd.DataFrame(np.random.default_rng(42).normal(size=(300,4)),index=d)
    i = 252+h
    p = pd.DataFrame(dict(ticker='X',date=[d[i],d[i+1],d[-1]+pd.Timedelta(days=8)]))
    _,x = inputs(p,h,n,{'X':v})
    assert not x[[0,2]].any()
    a = v.values
    u = a[:252,:3]
    q = a[h+1:i+1,:3] if n==457 else a[h+1:i+1,3:]
    expected = (a[i-h+1:i+1,:3].mean(0) if n==456
                else a[i,:3]*(u*q).sum(0)/(1+(u*u).sum(0)))
    np.testing.assert_allclose(x[1],expected,atol=1.e-14)
    v.iloc[i+1:] = 111
    np.testing.assert_array_equal(x,inputs(p,h,n,{'X':v})[1])
    assert not signals(v*0,h,n).values.any()


def test_zero():
    a = np.zeros((64,9))
    a[0,8] = a[63,8] = 1
    assert risk(a).item()==0
    a[1,7] = 1
    assert risk(a).item()==np.log1p(9)
