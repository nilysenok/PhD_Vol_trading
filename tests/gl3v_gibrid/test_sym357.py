import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug357_359 import deviations,contrast
from models_v2.gl3v.gibrid.krug354_356 import lead


def test_reversal():
    p,v = np.random.default_rng(42).normal(size=(2,10,51))
    x = contrast(pd.DataFrame(lead(p,v)))
    y = contrast(pd.DataFrame(lead(p[:,::-1],v[:,::-1])))
    np.testing.assert_allclose(x,y*[-1,1,1])


def test_common_history():
    a = pd.DataFrame({354:[.5]*70,355:.25,356:.75})
    a.loc[1,354] = np.nan
    x = deviations(a)
    assert x.dropna().index.min()==64 and not x.dropna().to_numpy().any()
    a.loc[67:,355] = 9.
    pd.testing.assert_frame_equal(x.loc[:66],deviations(a).loc[:66])
