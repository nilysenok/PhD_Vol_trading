import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug453_455 import project


@pytest.mark.parametrize('n',[453,454,455])
def test_time_and_units(n):
    x = np.random.default_rng(42).normal(size=(77,9))
    v = project(x,n)
    np.testing.assert_allclose(v,project(x[:,[6,5,4,0,1,2,3,7,8]]*np.arange(1,10),n),atol=1e-14)
    x[71:] = 999
    np.testing.assert_array_equal(v[:8],project(x,n)[:8])
    assert project(x[:63],n).shape==(0,3)
    for j in (0,7):
        a = x.copy()
        a[:,j] = 0
        assert not project(a,n).any()


def test_exact():
    a = np.zeros((64,9))
    a[0,7] = 1
    a[1,8] = 1
    a[1,0] = 1
    a[2:9,:7] = np.eye(7)
    a[-1,0] = a[-1,8] = np.sqrt(2/63)
    np.testing.assert_allclose(project(a,453),[[1/7,1/7,np.sqrt(6)/7]])
    np.testing.assert_allclose(project(a,454),[[1,1,0]])
    np.testing.assert_allclose(project(a,455),[[0,0,0]])
    a[:,8] = 0
    assert not project(a,454).any()
    assert not project(a,455).any()
