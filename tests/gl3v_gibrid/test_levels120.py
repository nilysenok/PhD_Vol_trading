import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug120_122 import levels,multiplier


def test_history_only():
    j = pd.Series(np.ones(150))
    r = j*2
    r.iloc[-1] = 100
    assert (levels(j,r,1).iloc[-1]==2).all()
    r.iloc[-2] = np.nan
    assert levels(j,r,22).iloc[-1].isna().all()


def test_additive():
    p = pd.DataFrame(dict(D=[2]*3,V=[3]*3,baseline=[1]*3))
    np.testing.assert_allclose(multiplier(p,pd.Series([np.nan,8,0]))*5,[5,8,3.5])
