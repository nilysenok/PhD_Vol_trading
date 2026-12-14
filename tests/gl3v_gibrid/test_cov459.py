import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug459_461 import pieces,contrast


@pytest.mark.parametrize('h',[1,5,22])
def test_identity(h):
    x = np.random.default_rng(42).normal(size=(75,9))
    v = pieces(x)
    a = x[:63,7]
    y = x[:63,8]
    u = y-a*(a@y)/(a@a)
    np.testing.assert_allclose(v[0,:,1:].sum(1),u**2/np.mean(u**2),atol=1.e-14)
    def raw(n):
        d = contrast(v,h,n)
        return d/(1-abs(d))
    np.testing.assert_allclose(raw(460)[:,0]-raw(459)[:,0],raw(461)[:,0],atol=1.e-14)
    np.testing.assert_allclose(v,pieces(x*np.arange(1,10)),atol=1.e-13)
    x[68:] = 0
    np.testing.assert_array_equal(v[:6],pieces(x)[:6])
    for j in (0,7,8):
        d = x.copy()
        d[:,j] = 0
        assert not pieces(d).any()
