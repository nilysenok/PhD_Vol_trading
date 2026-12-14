import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug441_443 import project


@pytest.mark.parametrize('n',[441,442,443])
def test_projection(n):
    v = np.zeros((64,5))
    v[:,4] = 1.
    v[:62,0] = np.tile([1.,-1.],31)
    v[:,3] = 2*v[:,0]+4
    v[:,0] += 3
    v[-1,0] = 4.
    v[-1,3] = 6.
    expected = np.sqrt(63/62)*(-1 if n==443 else 1)
    np.testing.assert_allclose(project(v,n),[[expected,0.,0.]])
    v[:,4] = 0.
    np.testing.assert_array_equal(project(v,n),0.)


@pytest.mark.parametrize('n',[441,442,443])
def test_prefix(n):
    x = np.random.default_rng(42).normal(size=(100,5))
    a = project(x,n)
    x[80:] *= -5
    np.testing.assert_array_equal(project(x,n)[:17],a[:17])
    np.testing.assert_array_equal(project(x[:80],n),a[:17])
    x[:,3] = 0.
    np.testing.assert_array_equal(project(x,n),0.)
