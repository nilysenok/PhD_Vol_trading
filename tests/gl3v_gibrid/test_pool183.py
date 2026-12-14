import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug183_185 import stats


def test_order():
    a = np.arange(1.,109.).reshape(1,-1)
    x = stats(a)
    np.testing.assert_allclose(x[183],[[1,54.5,108]])
    np.testing.assert_allclose(x[184],[[11.7,54.5,97.3]])
    np.testing.assert_allclose(x[185],[[2,54.5,107]])
    with pytest.raises(ValueError):
        stats(a[:,1:])
    a[0,0] = np.nan
    with pytest.raises(ValueError):
        stats(a)
