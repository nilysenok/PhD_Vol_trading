import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug462_464 import contrast,decompose


@pytest.mark.parametrize('h',[1,5,22])
def test_separate(h):
    x = np.random.default_rng(42).normal(size=(90,9))
    v = decompose(x,h)
    u = x.copy()
    u[63:] *= 10
    for a,b in zip(v[:3],decompose(u,h)[:3]):
        np.testing.assert_array_equal(a[0,:63],b[0,:63])
    u = x.copy()
    u[63+h:] = 0
    def raw(n):
        d = contrast(x,h,n)
        np.testing.assert_array_equal(d[0],contrast(u,h,n)[0])
        assert not contrast(x*0,h,n).any()
        return d/(1-abs(d))
    a,b,c = map(raw,[462,463,464])
    np.testing.assert_allclose(a[:,0],b[:,:2].sum(1),atol=1.e-13)
    np.testing.assert_allclose(a[:,2],c[:,1:].sum(1),atol=1.e-13)
