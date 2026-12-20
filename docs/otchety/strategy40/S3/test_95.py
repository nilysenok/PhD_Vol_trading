import numpy as np
from unittest.mock import patch
import gated
import rules95

def measured(n,f,g):
    with patch.object(rules95,"prepare",lambda f,g:None):
        return gated.measured(n,f,g)


def sample():
    rng = np.random.default_rng(116)
    c = 100+np.cumsum(rng.normal(size=(990,17)),0)
    z = np.ones_like(c,bool)
    c[130:140,2] = np.nan
    v = rng.integers(1,100,size=c.shape).astype(float)
    v[201,1] = np.nan
    v[:,3] = 4
    v[303,4] = 1e5
    return type('F',(),dict(close=c[::9]))(),dict(k=z,right=z&(np.arange(len(c))[:,None]>299),
            v=v,o=c,h=c+1,l=c-1,c=c)


def test_equal():
    f,g = sample()
    _,a = measured(95,f,g)
    g['v'][700:] = 9999
    _,b = measured(95,f,g)
    for k in 'ABC':
        np.testing.assert_array_equal(a[k][:,3],a[k+'2'][:,3])
        np.testing.assert_array_equal(a[k][:700],b[k][:700])
        assert (a[k]!=a[k+'2']).any()


def test_burst():
    f,g = sample()
    g['c'][:,0] = 1
    _,a = measured(95,f,g)
    assert a['C'][25,0] and not a['C'][26:,0].any()
    assert a['B'][187,0] and not a['B'][188:,0].any()


def test_requires_log():
    import pytest
    with patch('liquid.pd.read_parquet',side_effect=AssertionError('unexpected read')):
        with pytest.raises(ValueError,match='START'):
            rules95.prepare(None,None)
