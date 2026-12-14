import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug477_479 import profile,normalize,movements


@pytest.mark.parametrize('n',[477,478,479])
def test_profile(n):
    v = np.ones((70,50))
    ok = np.ones(70,dtype=bool)
    p = profile(v,ok)
    assert np.isnan(p[:63]).all()
    np.testing.assert_allclose(p[63:],1.)
    v[63,0] = 100
    a = profile(v,ok)
    np.testing.assert_array_equal(a[:64],p[:64])
    assert a[64,0]>1
    np.testing.assert_allclose(profile(v*7,ok),a)
    r = np.ones((70,51,17))
    r[65,:,12:] = 0
    x,z = normalize(r,v,n)
    valid = movements(x,z,471)[0]
    assert not valid[:63].any() and valid[63].all() and not valid[65].any()
    r[66:] = 100
    np.testing.assert_array_equal(normalize(r,v,n)[0][:66],x[:66])
