import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug186_188 import apply,ratios


def test_scale():
    l = np.ones(3)
    np.testing.assert_allclose(ratios(np.array([1.e-4,np.nan,1.e5]),l),[-2,0,2])
    for bad in (0,-1,np.inf):
        with pytest.raises(ValueError):
            ratios(np.array([1.,bad,1.]),l)


def test_dividend():
    p = pd.DataFrame(dict(C=[2.],M=3.,w=.25,L=2.,f_harj=6.,D=7.))
    np.testing.assert_allclose(apply(p,np.log(2)),[50.])
