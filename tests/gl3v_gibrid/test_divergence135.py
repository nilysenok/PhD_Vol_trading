import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug135_137 import divergence


def test_sign():
    l = pd.Series([.01,1,100])
    k = pd.Series([1.,1,1])
    s = divergence(l,k,135)
    np.testing.assert_allclose(s,[-np.log(2),0,np.log(2)])
    assert (divergence(l,k,136)>=0).all()
    assert (divergence(l,k,137)<=0).all()
    np.testing.assert_array_equal(s,divergence(l,k,136)+divergence(l,k,137))
    with pytest.raises(ValueError):
        divergence(l,0*k,135)
